// The 27B's ANE block through the private AppleNeuralEngine framework (docs/ane-private.md, target-qwen4.md §A1).
// The runtime (ane_load / ane_eval / ane_put / ane_get) and the MIL emitter are plain C functions over ObjC, kept
// liftable into src/ (A2).
// Build: xcrun clang -O2 -fobjc-arc -framework Foundation -framework IOSurface -framework IOKit -framework CoreML -ldl -o ane_block tools/ane_block.m
// Run:   ./ane_block multi          3 inputs (two [1, C, 1, S] and a 2-D weight), 3 outputs, vs the CPU
//        ./ane_block block S input|fp16|q4 LAYER... [-c] [-n N]
//            the 27B's dense block for each LAYER (0 none_linear, 1 linear_linear, 3 linear_full, 4 full_linear) at
//            chunk S, weights as inputs or baked; times N evals; -c compares with Core ML's block (ane.py build),
//            failing on any difference
//        ./ane_block hold S input|fp16|q4 LAYER...   all loaded at once: the memory they hold
//        ./ane_block q4check LAYER...   CPU: the q4 blocks' weights equal MLX's dequant exactly
//        ./ane_block limit N keep|free   compile + load N distinct tiny programs in one process
//        ./ane_block procedures      one program, two functions (S 32, S 64), each run by procedure index
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <IOSurface/IOSurface.h>
#import <dlfcn.h>
#import <mach/mach.h>
#import <mach/mach_time.h>
#import <objc/message.h>
#import <sys/mman.h>
#import <sys/stat.h>

static double now_ms(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e6;
}

static float urand(void) { return (float)arc4random_uniform(2001) / 1000.0f - 1.0f; }

// ---- runtime ----

// Core ML's weight blob (MILBlob v2): 64-byte file header {u32 count, u32 version 2}, then per tensor a 64-byte chunk
// header {u32 sentinel 0xDEADBEEF, u32 dtype (1 fp16, 4 int8, 11 uint4), u64 bytes, u64 absolute data offset} and
// the data, 64-byte aligned. Returns the BLOBFILE offset (the chunk header's).
static size_t blob_add(NSMutableData* b, uint32_t dtype, size_t bytes, void** data) {
    if (!b.length) [b setLength:64];
    size_t at = b.length;
    [b increaseLengthBy:64 + ((bytes + 63) & ~(size_t)63)];
    uint8_t* h = (uint8_t*)b.mutableBytes + at;
    *(uint32_t*)h = 0xDEADBEEF; *(uint32_t*)(h + 4) = dtype; *(uint64_t*)(h + 8) = bytes; *(uint64_t*)(h + 16) = at + 64;
    ++*(uint32_t*)b.mutableBytes; ((uint8_t*)b.mutableBytes)[4] = 2;
    *data = h + 64;
    return at;
}

enum { MAX_IO = 32 };
typedef struct {
    id model, req;
    int nin, nout;
    IOSurfaceRef in[MAX_IO], out[MAX_IO];
    NSDictionary *in_attr[MAX_IO], *out_attr[MAX_IO];  // LiveInputList / LiveOutputList entries: Name, strides, sizes
    NSString* dir;
    double compile_ms, load_ms;
    bool cached;  // compiled program found in aned's cache: no compile
} Ane;

static IOSurfaceRef surface(size_t bytes) {
    return IOSurfaceCreate((__bridge CFDictionaryRef) @{(id)kIOSurfaceWidth : @(bytes), (id)kIOSurfaceHeight : @1,
        (id)kIOSurfaceBytesPerElement : @1, (id)kIOSurfaceBytesPerRow : @(bytes), (id)kIOSurfaceAllocSize : @(bytes),
        (id)kIOSurfacePixelFormat : @0});
}

static void ane_free(Ane* a) {
    if (!a) return;
    NSError* e = nil;
    if (a->req) ((BOOL(*)(id, SEL, unsigned, NSError**))objc_msgSend)(a->model, @selector(unloadWithQoS:error:), 21, &e);
    for (int i = 0; i < a->nin; i++) CFRelease(a->in[i]);
    for (int i = 0; i < a->nout; i++) CFRelease(a->out[i]);
    if (a->dir) [NSFileManager.defaultManager removeItemAtPath:a->dir error:nil];
    a->model = a->req = nil; a->dir = nil;
    for (int i = 0; i < MAX_IO; i++) a->in_attr[i] = a->out_attr[i] = nil;
    free(a);
}

// Compile + load MIL text with its weight blob; one IOSurface per live input / output, sized from the load reply
// (each channel's plane is padded to 64 bytes), in the reply's order: inputs and outputs each sorted by name, not as
// the function lists them (bind by name: ane_put / ane_get). NULL (message on stderr) on any failure.
static Ane* ane_load(NSString* mil, NSData* blob) {
    static bool opened;
    if (!opened && !(opened = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW))) {
        fprintf(stderr, "no AppleNeuralEngine.framework\n");
        return NULL;
    }
    Ane* a = calloc(1, sizeof(Ane));
    NSData* text = [mil dataUsingEncoding:NSUTF8StringEncoding];
    if (!blob.length) blob = [NSMutableData dataWithLength:64];
    id desc = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(NSClassFromString(@"_ANEInMemoryModelDescriptor"),
        @selector(modelWithMILText:weights:optionsPlist:), text, @{@"@model_path/weights/weight.bin" : @{@"offset" : @0, @"data" : blob}}, nil);
    a->model = desc ? ((id(*)(Class, SEL, id))objc_msgSend)(NSClassFromString(@"_ANEInMemoryModel"), @selector(inMemoryModelWithDescriptor:), desc) : nil;
    if (!a->model) { fprintf(stderr, "descriptor refused\n"); free(a); return NULL; }
    // the compiler reads the model from a directory (model.mil + weights/weight.bin; it refuses the in-memory model
    // without it) and only from NSTemporaryDirectory: elsewhere (the T5 drive) a cold compile fails with
    // "verifyBundleAtPath: invalid model". It is on the internal disk, so the directory is deleted right after load.
    a->dir = [NSTemporaryDirectory() stringByAppendingPathComponent:((id(*)(id, SEL))objc_msgSend)(a->model, @selector(hexStringIdentifier))];
    NSFileManager* fm = NSFileManager.defaultManager;
    [fm createDirectoryAtPath:[a->dir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
    [text writeToFile:[a->dir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    NSString* wpath = [a->dir stringByAppendingPathComponent:@"weights/weight.bin"];
    [blob writeToFile:wpath atomically:YES];
    // the model keeps its descriptor and so the blob: hand it the file, mapped (clean pages), not the caller's copy
    NSData* mapped = [NSData dataWithContentsOfFile:wpath options:NSDataReadingMappedAlways error:nil];
    if (mapped.length == blob.length) {
        desc = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(NSClassFromString(@"_ANEInMemoryModelDescriptor"),
            @selector(modelWithMILText:weights:optionsPlist:), text, @{@"@model_path/weights/weight.bin" : @{@"offset" : @0, @"data" : mapped}}, nil);
        a->model = ((id(*)(Class, SEL, id))objc_msgSend)(NSClassFromString(@"_ANEInMemoryModel"), @selector(inMemoryModelWithDescriptor:), desc);
    }
    NSError* e = nil;
    double t0 = now_ms();
    // aned keeps compiled programs across processes, keyed by the model's identifier (a hash of MIL + weights)
    if (getenv("ANE_PURGE")) ((void(*)(id, SEL))objc_msgSend)(a->model, @selector(purgeCompiledModel));
    a->cached = ((BOOL(*)(id, SEL))objc_msgSend)(a->model, @selector(compiledModelExists));
    bool ok = a->cached || ((BOOL(*)(id, SEL, unsigned, id, NSError**))objc_msgSend)(a->model, @selector(compileWithQoS:options:error:), 21, @{}, &e);
    a->compile_ms = now_ms() - t0;
    ok = ok && ((BOOL(*)(id, SEL, unsigned, id, NSError**))objc_msgSend)(a->model, @selector(loadWithQoS:options:error:), 21, @{}, &e);
    a->load_ms = now_ms() - t0 - a->compile_ms;
    if (!ok) { fprintf(stderr, "compile/load: %s\n", e.description.UTF8String); ane_free(a); return NULL; }
    [fm removeItemAtPath:a->dir error:nil];  // the model keeps the weight file mapped: its pages stay valid
    a->dir = nil;
    NSDictionary* live = ((NSDictionary*)((id(*)(id, SEL))objc_msgSend)(a->model, @selector(modelAttributes)))[@"NetworkStatusList"][0];
    NSArray *ins = live[@"LiveInputList"], *outs = live[@"LiveOutputList"];
    if (ins.count > MAX_IO || outs.count > MAX_IO) { fprintf(stderr, "too many inputs / outputs\n"); ane_free(a); return NULL; }
    NSMutableArray *io_in = [NSMutableArray array], *io_out = [NSMutableArray array], *idx_in = [NSMutableArray array], *idx_out = [NSMutableArray array];
    Class IO = NSClassFromString(@"_ANEIOSurfaceObject");
    for (NSDictionary* d in ins) {
        a->in_attr[a->nin] = d;
        a->in[a->nin] = surface([d[@"BatchStride"] unsignedLongValue] * [d[@"Batches"] unsignedLongValue]);
        [io_in addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(IO, @selector(objectWithIOSurface:), a->in[a->nin])];
        [idx_in addObject:@(a->nin++)];
    }
    for (NSDictionary* d in outs) {
        a->out_attr[a->nout] = d;
        a->out[a->nout] = surface([d[@"BatchStride"] unsignedLongValue] * [d[@"Batches"] unsignedLongValue]);
        [io_out addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(IO, @selector(objectWithIOSurface:), a->out[a->nout])];
        [idx_out addObject:@(a->nout++)];
    }
    a->req = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(NSClassFromString(@"_ANERequest"),
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        io_in, idx_in, io_out, idx_out, nil, nil, @0);
    return a;
}

static bool ane_eval(Ane* a) {
    NSError* e = nil;
    if (((BOOL(*)(id, SEL, unsigned, id, id, NSError**))objc_msgSend)(a->model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, a->req, &e))
        return true;
    fprintf(stderr, "eval: %s\n", e.description.UTF8String);
    return false;
}

// The live input / output named `name` (outputs are "<name>@output"); -1 if none.
static int ane_find(NSDictionary* const* attr, int n, const char* name) {
    NSString* s = @(name), *o = [s stringByAppendingString:@"@output"];
    for (int i = 0; i < n; i++)
        if ([attr[i][@"Name"] isEqual:s] || [attr[i][@"Name"] isEqual:o]) return i;
    return -1;
}

// Element (c, h, w) of a live tensor (MIL [1, C, H, W], or [H, W] as C = 1) in its surface: planes and rows padded.
static size_t ane_offset(NSDictionary* d, size_t c, size_t h, size_t w) {
    return c * [d[@"PlaneStride"] unsignedLongValue] + h * [d[@"RowStride"] unsignedLongValue] + w * 2;
}

// Copy a dense float [C][H][W] array to / from the named input / output (fp16 on the ANE).
static void ane_io(NSDictionary* d, IOSurfaceRef s, float* v, bool put) {
    size_t C = [d[@"Channels"] unsignedLongValue], H = [d[@"Height"] unsignedLongValue], W = [d[@"Width"] unsignedLongValue];
    uint8_t* base = IOSurfaceGetBaseAddress(s);
    for (size_t c = 0; c < C; c++)
        for (size_t h = 0; h < H; h++) {
            _Float16* row = (_Float16*)(base + ane_offset(d, c, h, 0));
            float* x = v + (c * H + h) * W;
            if (put) for (size_t w = 0; w < W; w++) row[w] = (_Float16)x[w];
            else for (size_t w = 0; w < W; w++) x[w] = (float)row[w];
        }
}
static bool ane_put(Ane* a, const char* name, const float* v) {
    int i = ane_find(a->in_attr, a->nin, name);
    if (i >= 0) ane_io(a->in_attr[i], a->in[i], (float*)v, true);
    return i >= 0;
}
static bool ane_get(Ane* a, const char* name, float* v) {
    int i = ane_find(a->out_attr, a->nout, name);
    if (i >= 0) ane_io(a->out_attr[i], a->out[i], v, false);
    return i >= 0;
}

// ---- MIL emitter ----

static int g_names;

static NSMutableString* mil_begin(void) {
    g_names = 0;
    return [NSMutableString stringWithString:
        @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, "
        @"{\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n"];
}

// "tensor<fp16, [a, b, ...]>" for n dims
static NSString* T(int n, const int* dims) {
    NSMutableString* s = [NSMutableString stringWithString:@"tensor<fp16, ["];
    for (int i = 0; i < n; i++) [s appendFormat:i ? @", %d" : @"%d", dims[i]];
    [s appendString:@"]>"];
    return s;
}
#define T4(a, b, c, d) T(4, (int[]){a, b, c, d})
#define T2(a, b) T(2, (int[]){a, b})

// Next value name, "v<n>"; numbering restarts with each program (mil_begin), so the same graph gives the same text
// (and hits aned's cache) whatever was built before it
static NSString* fresh(void) { return [NSString stringWithFormat:@"v%d", g_names++]; }

// A const: `type name = const()[name = string("name"), val = type(literal)]`, e.g. ("bool", "true"),
// ("tensor<int32, [2]>", "[1, 1]").
static NSString* cst(NSMutableString* m, NSString* type, NSString* literal) {
    NSString* v = fresh();
    [m appendFormat:@"        %@ %@ = const()[name = string(\"%@\"), val = %@(%@)];\n", type, v, v, type, literal];
    return v;
}

// An op: `type v = name(args)[name = string("v")]`, v given (an output's name) or fresh
static NSString* opv(NSMutableString* m, NSString* v, NSString* type, NSString* name, NSString* args) {
    [m appendFormat:@"        %@ %@ = %@(%@)[name = string(\"%@\")];\n", type, v, name, args, v];
    return v;
}
static NSString* op(NSMutableString* m, NSString* type, NSString* name, NSString* args) { return opv(m, fresh(), type, name, args); }

static NSString* ints(int n, const int* v) {
    NSMutableString* s = [NSMutableString stringWithFormat:@"[%d", v[0]];
    for (int i = 1; i < n; i++) [s appendFormat:@", %d", v[i]];
    [s appendString:@"]"];
    return s;
}
static NSString* cints(NSMutableString* m, int n, const int* v) {
    return cst(m, [NSString stringWithFormat:@"tensor<int32, [%d]>", n], ints(n, v));
}
#define CI(m, ...) cints(m, sizeof((int[]){__VA_ARGS__}) / sizeof(int), (int[]){__VA_ARGS__})

static NSString* reshape(NSMutableString* m, NSString* x, int n, const int* dims) {
    return op(m, T(n, dims), @"reshape", [NSString stringWithFormat:@"x = %@, shape = %@", x, cints(m, n, dims)]);
}

// y [N, S] = w [N, K] x [K, S]
static NSString* matmul(NSMutableString* m, NSString* w, NSString* x, int N, int S) {
    NSString* f = cst(m, @"bool", @"false");
    return op(m, T2(N, S), @"matmul", [NSString stringWithFormat:@"transpose_x = %@, transpose_y = %@, x = %@, y = %@", f, f, w, x]);
}

// ---- checks ----

static double cosine(const float* a, const float* b, size_t n) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < n; i++) ab += (double)a[i] * b[i], aa += (double)a[i] * a[i], bb += (double)b[i] * b[i];
    return ab / sqrt(aa * bb);
}
// max |a - b| over max |b|
static double rel_err(const float* a, const float* b, size_t n) {
    double e = 0, top = 0;
    for (size_t i = 0; i < n; i++) e = fmax(e, fabs((double)a[i] - b[i])), top = fmax(top, fabs((double)b[i]));
    return top > 0 ? e / top : INFINITY;
}

// 3 inputs, 3 outputs, inputs not in name order: y = a + b, m = w·a, n = w·(a * b). Eval twice with new inputs (a
// stale-surface bug would pass once).
static int multi(void) {
    enum { C = 256, S = 64, N = 384 };
    NSMutableString* m = mil_begin();
    [m appendFormat:@"    func main<ios18>(%@ b, %@ a, %@ w) {\n", T4(1, C, 1, S), T4(1, C, 1, S), T2(N, C)];
    NSString* y = op(m, T4(1, C, 1, S), @"add", @"x = a, y = b");
    NSString* ab = op(m, T4(1, C, 1, S), @"mul", @"x = a, y = b");
    NSString* mm = matmul(m, @"w", reshape(m, @"a", 2, (int[]){C, S}), N, S);
    NSString* nn = matmul(m, @"w", reshape(m, ab, 2, (int[]){C, S}), N, S);
    [m appendFormat:@"    } -> (%@, %@, %@);\n}\n", y, mm, nn];
    Ane* k = ane_load(m, nil);
    if (!k) return 1;
    printf("live inputs:");
    for (int i = 0; i < k->nin; i++) printf(" %s", [k->in_attr[i][@"Name"] UTF8String]);
    printf(", outputs:");
    for (int i = 0; i < k->nout; i++) printf(" %s", [k->out_attr[i][@"Name"] UTF8String]);
    printf("\n");
    float *a = malloc(C * S * 4), *b = malloc(C * S * 4), *w = malloc(N * C * 4), *got = malloc(N * S * 4), *ref = malloc(N * S * 4);
    int bad = 0;
    for (int round = 0; round < 2; round++) {
        for (int i = 0; i < C * S; i++) a[i] = urand(), b[i] = urand();
        for (int i = 0; i < N * C; i++) w[i] = urand() / 16;
        if (!ane_put(k, "a", a) || !ane_put(k, "b", b) || !ane_put(k, "w", w) || !ane_eval(k)) return 1;
        const char* names[] = {y.UTF8String, mm.UTF8String, nn.UTF8String};
        for (int o = 0; o < 3; o++) {
            size_t n = o ? N * S : C * S;
            for (size_t i = 0; i < n; i++) {
                if (!o) { ref[i] = a[i] + b[i]; continue; }
                size_t r = i / S, s = i % S;
                float acc = 0;
                for (int c = 0; c < C; c++) acc += w[r * C + c] * a[c * S + s] * (o == 2 ? b[c * S + s] : 1);
                ref[i] = acc;
            }
            if (!ane_get(k, names[o], got)) return 1;
            double e = rel_err(got, ref, n);
            printf("round %d output %d (%s): rel err %.1e cos %.6f\n", round, o, names[o], e, cosine(got, ref, n));
            bad |= e > 1e-2;
        }
    }
    ane_free(k);
    printf(bad ? "FAIL\n" : "PASS\n");
    return bad;
}

// ---- the 27B's weights: the engine's weights cache (safetensors, MLX 4-bit: uint32 words of 8 nibbles, low
// first; a bf16 scale and bias per 64 inputs) ----

static NSString* const WEIGHTS = @"/Volumes/T5/cache/mllm/weights/models--mlx-community--Qwen3.6-27B-4bit-29f0cc98cd90-v3";
static NSString* const COREML = @"/Volumes/T5/cache/mllm/ane/models--mlx-community--Qwen3.6-27B-4bit-29f0cc98cd90";
static NSMutableDictionary* g_tensors;  // name -> pointer (NSValue)

static bool weights_open(void) {
    if (g_tensors) return true;
    g_tensors = [NSMutableDictionary dictionary];
    for (NSString* f in [NSFileManager.defaultManager contentsOfDirectoryAtPath:WEIGHTS error:nil]) {
        if (![f hasSuffix:@".safetensors"]) continue;
        int fd = open([WEIGHTS stringByAppendingPathComponent:f].UTF8String, O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st)) return false;
        uint8_t* p = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (p == MAP_FAILED) return false;
        uint64_t n = *(uint64_t*)p;
        NSDictionary* h = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytesNoCopy:p + 8 length:n freeWhenDone:NO] options:0 error:nil];
        for (NSString* k in h)
            if (![k isEqual:@"__metadata__"])
                g_tensors[k] = [NSValue valueWithPointer:p + 8 + n + [h[k][@"data_offsets"][0] unsignedLongLongValue]];
    }
    return g_tensors.count > 0;
}

static const void* tensor(int layer, NSString* name) {
    NSValue* v = g_tensors[[NSString stringWithFormat:@"language_model.model.layers.%d.%@", layer, name]];
    if (!v) { fprintf(stderr, "no tensor layers.%d.%s\n", layer, name.UTF8String); exit(1); }
    return v.pointerValue;
}

static float bf16(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// ---- the block (py/mmmllm/ane.py _build's graph, Qwen3.6-27B shapes) ----
// Dense block for layer i: x, o -> o_proj(i-1) + residual -> norm, FFN(i-1) + residual -> norm -> projections of
// layer i. Activations are [1, C, 1, S] (the ANE's layout: a plane per channel); each linear is cut into
// Cin <= 1024 x Cout <= 4096 pieces (4x the unsplit speed). Outputs out_<field>, the Workspace field each fills.

enum { H = 5120, INTER = 17408, HD = 256, NH = 24, NKV = 4, ODIM = 6144 };
typedef enum { W_INPUT, W_FP16, W_Q4 } Route;
static const char* kRoute[] = {"input", "fp16", "q4"};

typedef struct { const char* name; NSString* tensor; int layer, N, K; } Mat;  // MLX 4-bit [N, K]
typedef struct { const char* name; NSString* tensor; int layer, C; bool head; } Gamma;  // head: [1, 1, C, 1]
typedef struct { int layer; bool prev, full; Mat mat[8]; int nmat; Gamma g[4]; int ng; const char* kind; } Block;

static bool is_full(int layer) { return layer % 4 == 3; }

static Block block_of(int layer) {
    Block b = {layer, layer > 0, is_full(layer)};
    int p = layer - 1;
    if (b.prev) {
        b.mat[b.nmat++] = (Mat){"o", is_full(p) ? @"self_attn.o_proj" : @"linear_attn.out_proj", p, H, ODIM};
        b.mat[b.nmat++] = (Mat){"gate", @"mlp.gate_proj", p, INTER, H};
        b.mat[b.nmat++] = (Mat){"up", @"mlp.up_proj", p, INTER, H};
        b.mat[b.nmat++] = (Mat){"down", @"mlp.down_proj", p, H, INTER};
        b.g[b.ng++] = (Gamma){"post", @"post_attention_layernorm.weight", p, H};
    }
    b.g[b.ng++] = (Gamma){"in", @"input_layernorm.weight", layer, H};
    if (b.full) {
        b.mat[b.nmat++] = (Mat){"q", @"self_attn.q_proj", layer, 2 * NH * HD, H};
        b.mat[b.nmat++] = (Mat){"k", @"self_attn.k_proj", layer, NKV * HD, H};
        b.mat[b.nmat++] = (Mat){"v", @"self_attn.v_proj", layer, NKV * HD, H};
        b.g[b.ng++] = (Gamma){"q", @"self_attn.q_norm.weight", layer, HD, true};
        b.g[b.ng++] = (Gamma){"k", @"self_attn.k_norm.weight", layer, HD, true};
    } else {
        b.mat[b.nmat++] = (Mat){"qkv", @"linear_attn.in_proj_qkv", layer, 10240, H};
        b.mat[b.nmat++] = (Mat){"z", @"linear_attn.in_proj_z", layer, 6144, H};
        b.mat[b.nmat++] = (Mat){"b", @"linear_attn.in_proj_b", layer, 48, H};
        b.mat[b.nmat++] = (Mat){"a", @"linear_attn.in_proj_a", layer, 48, H};
    }
    b.kind = !b.prev ? (b.full ? "none_full" : "none_linear")
                     : is_full(p) ? (b.full ? "full_full" : "full_linear") : (b.full ? "linear_full" : "linear_linear");
    return b;
}

static const Mat* mat(const Block* b, const char* name) {
    for (int i = 0; i < b->nmat; i++)
        if (!strcmp(b->mat[i].name, name)) return &b->mat[i];
    return NULL;
}
static const Gamma* gam(const Block* b, const char* name) {
    for (int i = 0; i < b->ng; i++)
        if (!strcmp(b->g[i].name, name)) return &b->g[i];
    return NULL;
}

// Row r of a 4-bit matrix as fp16 (scale * q + bias rounded once, as the GPU's dequant_q4 writes it)
static void dequant_row(const Mat* w, int r, _Float16* out) {
    const uint32_t* q = (const uint32_t*)tensor(w->layer, [w->tensor stringByAppendingString:@".weight"]) + (size_t)r * w->K / 8;
    const uint16_t* s = (const uint16_t*)tensor(w->layer, [w->tensor stringByAppendingString:@".scales"]) + (size_t)r * w->K / 64;
    const uint16_t* z = (const uint16_t*)tensor(w->layer, [w->tensor stringByAppendingString:@".biases"]) + (size_t)r * w->K / 64;
    for (int i = 0; i < w->K; i++)
        out[i] = (_Float16)(bf16(s[i / 64]) * (float)((q[i / 8] >> (4 * (i % 8))) & 15) + bf16(z[i / 64]));
}

// Exact MLX 4-bit as the ANE compiler takes it (only a scale per output row; none per 64-input block):
// rows co .. co + np, inputs ci .. ci + kp of w as a grouped conv's weight [G np, 64] (G = kp / 64), row b * np + r =
// block b of row co + r: data the 32 bytes MLX stores (nibbles low first, as MILBlob uint4), scale its fp16 scale.
static void q4_piece(const Mat* w, int co, int np, int ci, int kp, uint8_t* data, _Float16* scale) {
    const uint8_t* q = tensor(w->layer, [w->tensor stringByAppendingString:@".weight"]);
    const uint16_t* s = tensor(w->layer, [w->tensor stringByAppendingString:@".scales"]);
    for (int b = 0; b < kp / 64; b++)
        for (int r = 0; r < np; r++) {
            size_t j = (size_t)(co + r) * (w->K / 64) + ci / 64 + b;
            memcpy(data + ((size_t)b * np + r) * 32, q + j * 32, 32);
            scale[(size_t)b * np + r] = (_Float16)bf16(s[j]);
        }
}
// MLX's bias of rows co .. co + np as fp16 [np, K / 64], for a conv over x's 64-input block sums
static void q4_bias(const Mat* w, int co, int np, _Float16* bias) {
    const uint16_t* z = tensor(w->layer, [w->tensor stringByAppendingString:@".biases"]);
    for (size_t i = 0; i < (size_t)np * (w->K / 64); i++) bias[i] = (_Float16)bf16(z[(size_t)co * (w->K / 64) + i]);
}

typedef struct {
    NSMutableString* m;
    NSMutableData* blob;
    Route route;
    int S;
    NSString *pt, *st, *pd, *dl;  // conv's constant arguments
} Graph;

static NSString* blobfile(size_t off) {
    return [NSString stringWithFormat:@"BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu))", off];
}

// conv of x [1, Cin, 1, S] with weight W [N, Cin / groups, 1, 1] -> [1, N, 1, S]
static NSString* conv(Graph* g, NSString* W, NSString* x, int N, int groups) {
    if (!g->pt) {
        g->pt = cst(g->m, @"string", @"\"valid\"");
        g->st = CI(g->m, 1, 1);
        g->pd = CI(g->m, 0, 0, 0, 0);
        g->dl = CI(g->m, 1, 1);
    }
    return op(g->m, T4(1, N, 1, g->S), @"conv", [NSString stringWithFormat:
        @"dilations = %@, groups = %@, pad = %@, pad_type = %@, strides = %@, weight = %@, x = %@",
        g->dl, cst(g->m, @"int32", [NSString stringWithFormat:@"%d", groups]), g->pd, g->pt, g->st, W, x]);
}

// y [1, N, 1, S] = w x for x [1, K, 1, S]; the route decides where w comes from
static NSString* lin(Graph* g, const Mat* w, NSString* x) {
    NSMutableString* m = g->m;
    int N = w->N, K = w->K, S = g->S;
    NSMutableArray* xs = [NSMutableArray array];
    for (int ci = 0; ci < K; ci += 1024) {
        int kp = MIN(1024, K - ci);
        NSString* p = op(m, T4(1, kp, 1, S), @"slice_by_index",
                         [NSString stringWithFormat:@"x = %@, begin = %@, end = %@", x, CI(m, 0, ci, 0, 0), CI(m, 1, ci + kp, 1, S)]);
        [xs addObject:g->route == W_INPUT ? reshape(m, p, 2, (int[]){kp, S}) : p];
    }
    NSString* sums = nil;  // q4: x's 64-input block sums [1, K / 64, 1, S], for MLX's bias
    if (g->route == W_Q4) {
        void* p;
        size_t off = blob_add(g->blob, 1, (size_t)K * 2, &p);
        for (int i = 0; i < K; i++) ((_Float16*)p)[i] = 1;
        NSString* ones = cst(m, T4(K / 64, 64, 1, 1), blobfile(off));
        sums = conv(g, ones, x, K / 64, K / 64);
    }
    NSMutableArray* cols = [NSMutableArray array];
    for (int co = 0; co < N; co += 4096) {
        int np = MIN(4096, N - co);
        NSString* acc = nil;
        for (int k = 0; k * 1024 < K; k++) {
            int ci = k * 1024, kp = MIN(1024, K - ci);
            NSString* y;
            if (g->route == W_INPUT) {
                NSString* wp = op(m, T2(np, kp), @"slice_by_index", [NSString stringWithFormat:@"x = w_%s, begin = %@, end = %@",
                                  w->name, CI(m, co, ci), CI(m, co + np, ci + kp)]);
                y = matmul(m, wp, xs[k], np, S);
            } else if (g->route == W_FP16) {
                void* p;
                size_t off = blob_add(g->blob, 1, (size_t)np * kp * 2, &p);
                _Float16* row = malloc((size_t)w->K * 2);
                for (int r = 0; r < np; r++) {
                    dequant_row(w, co + r, row);
                    memcpy((_Float16*)p + (size_t)r * kp, row + ci, (size_t)kp * 2);
                }
                free(row);
                y = conv(g, cst(m, T4(np, kp, 1, 1), blobfile(off)), xs[k], np, 1);
            } else {
                // exact MLX 4-bit: a grouped conv whose row b * np + r is 64-input block b of row co + r (uint4 data
                // as stored, its scale), then the G blocks' outputs summed (slice + add: 3.8x faster than reshape +
                // reduce_sum over [1, G, np, S])
                int G = kp / 64;
                void *pd, *ps;
                size_t od = blob_add(g->blob, 11, (size_t)G * np * 32, &pd), os = blob_add(g->blob, 1, (size_t)G * np * 2, &ps);
                q4_piece(w, co, np, ci, kp, pd, ps);
                NSString* W = op(m, T4(G * np, 64, 1, 1), @"constexpr_blockwise_shift_scale", [NSString stringWithFormat:
                    @"data = tensor<uint4, [%d, 64, 1, 1]>(%@), scale = %@(%@)", G * np, blobfile(od), T4(G * np, 1, 1, 1), blobfile(os)]);
                NSString* all = conv(g, W, xs[k], G * np, G);
                y = nil;
                for (int b = 0; b < G; b++) {
                    NSString* part = op(m, T4(1, np, 1, S), @"slice_by_index", [NSString stringWithFormat:@"x = %@, begin = %@, end = %@",
                                        all, CI(m, 0, b * np, 0, 0), CI(m, 1, (b + 1) * np, 1, S)]);
                    y = y ? op(m, T4(1, np, 1, S), @"add", [NSString stringWithFormat:@"x = %@, y = %@", y, part]) : part;
                }
            }
            acc = acc ? op(m, g->route == W_INPUT ? T2(np, S) : T4(1, np, 1, S), @"add", [NSString stringWithFormat:@"x = %@, y = %@", acc, y]) : y;
        }
        if (g->route == W_Q4) {  // + MLX's bias: sum over blocks b of bias[o, b] * (sum of x over block b)
            void* p;
            size_t off = blob_add(g->blob, 1, (size_t)np * (K / 64) * 2, &p);
            q4_bias(w, co, np, p);
            NSString* bias = conv(g, cst(m, T4(np, K / 64, 1, 1), blobfile(off)), sums, np, 1);
            acc = op(m, T4(1, np, 1, S), @"add", [NSString stringWithFormat:@"x = %@, y = %@", acc, bias]);
        }
        [cols addObject:acc];
    }
    bool two_d = g->route == W_INPUT;
    NSString* y = cols.count == 1 ? cols[0] : op(m, two_d ? T2(N, S) : T4(1, N, 1, S), @"concat", [NSString stringWithFormat:
        @"axis = %@, interleave = %@, values = (%@)", cst(m, @"int32", two_d ? @"0" : @"1"), cst(m, @"bool", @"false"),
        [cols componentsJoinedByString:@", "]]);
    return two_d ? reshape(m, y, 4, (int[]){1, N, 1, S}) : y;
}

// A norm scale: an input g_<name> (weights-as-inputs) or a baked fp16 const; [1, C, 1, 1], or [1, 1, C, 1] per head
static NSString* gamma_of(Graph* g, const Gamma* gm) {
    if (g->route == W_INPUT) return [NSString stringWithFormat:@"g_%s", gm->name];
    void* p;
    size_t off = blob_add(g->blob, 1, (size_t)gm->C * 2, &p);
    const uint16_t* v = tensor(gm->layer, gm->tensor);
    for (int i = 0; i < gm->C; i++) ((_Float16*)p)[i] = (_Float16)bf16(v[i]);
    return cst(g->m, gm->head ? T4(1, 1, gm->C, 1) : T4(1, gm->C, 1, 1), blobfile(off));
}

// RMSNorm over axis `axis` of x [d0, d1, d2, d3] as layer_norm over [x, -x] (mean 0: no fp16 x^2 overflow), times gamma
static NSString* rms(Graph* g, NSString* x, const int* d, int axis, NSString* gamma, NSString* out) {
    NSMutableString* m = g->m;
    int d2[4] = {d[0], d[1], d[2], d[3]};
    d2[axis] *= 2;
    NSString* neg = op(m, T(4, d), @"mul", [NSString stringWithFormat:@"x = %@, y = %@", x, cst(m, @"fp16", @"-0x1p+0")]);
    NSString* both = op(m, T(4, d2), @"concat", [NSString stringWithFormat:@"axis = %@, interleave = %@, values = (%@, %@)",
                        cst(m, @"int32", [NSString stringWithFormat:@"%d", axis]), cst(m, @"bool", @"false"), x, neg]);
    NSString* n = op(m, T(4, d2), @"layer_norm", [NSString stringWithFormat:@"axes = %@, epsilon = %@, x = %@",
                     CI(m, axis), cst(m, @"fp16", @"0x1.1p-20"), both]);
    NSString* half = op(m, T(4, d), @"slice_by_index", [NSString stringWithFormat:@"x = %@, begin = %@, end = %@", n,
                        CI(m, 0, 0, 0, 0), cints(m, 4, d)]);
    return opv(m, out ? out : fresh(), T(4, d), @"mul", [NSString stringWithFormat:@"x = %@, y = %@", half, gamma]);
}

// The block's MIL text; baked weights go into blob
static NSString* block_mil(const Block* b, int S, Route route, NSMutableData* blob) {
    Graph G = {mil_begin(), blob, route, S}, *g = &G;
    NSMutableString* m = g->m;
    NSMutableArray* args = [NSMutableArray arrayWithObject:[NSString stringWithFormat:@"%@ x", T4(1, H, 1, S)]];
    if (b->prev) [args addObject:[NSString stringWithFormat:@"%@ o", T4(1, mat(b, "o")->K, 1, S)]];
    if (route == W_INPUT) {
        for (int i = 0; i < b->nmat; i++) [args addObject:[NSString stringWithFormat:@"%@ w_%s", T2(b->mat[i].N, b->mat[i].K), b->mat[i].name]];
        for (int i = 0; i < b->ng; i++)
            [args addObject:[NSString stringWithFormat:@"%@ g_%s", b->g[i].head ? T4(1, 1, b->g[i].C, 1) : T4(1, b->g[i].C, 1, 1), b->g[i].name]];
    }
    [m appendFormat:@"    func main<ios18>(%@) {\n", [args componentsJoinedByString:@", "]];
    NSMutableArray* outs = [NSMutableArray array];
    NSString* x = @"x";
    const int dH[4] = {1, H, 1, S};
    if (b->prev) {
        NSString* h = op(m, T4(1, H, 1, S), @"add", [NSString stringWithFormat:@"x = x, y = %@", lin(g, mat(b, "o"), @"o")]);
        NSString* hn = rms(g, h, dH, 1, gamma_of(g, gam(b, "post")), nil);
        NSString* act = op(m, T4(1, INTER, 1, S), @"mul", [NSString stringWithFormat:@"x = %@, y = %@",
                           op(m, T4(1, INTER, 1, S), @"silu", [NSString stringWithFormat:@"x = %@", lin(g, mat(b, "gate"), hn)]),
                           lin(g, mat(b, "up"), hn)]);
        x = opv(m, @"out_x", T4(1, H, 1, S), @"add", [NSString stringWithFormat:@"x = %@, y = %@", h, lin(g, mat(b, "down"), act)]);
        [outs addObject:x];
    }
    NSString* xn = rms(g, x, dH, 1, gamma_of(g, gam(b, "in")), nil);
    if (b->full) {
        // q_proj gives each head's q then its gate: [1, NH, 2 HD, S], split on axis 2; q and k get a per-head RMSNorm
        NSString* qg = reshape(m, lin(g, mat(b, "q"), xn), 4, (int[]){1, NH, 2 * HD, S});
        NSString* q = op(m, T4(1, NH, HD, S), @"slice_by_index", [NSString stringWithFormat:@"x = %@, begin = %@, end = %@", qg, CI(m, 0, 0, 0, 0), CI(m, 1, NH, HD, S)]);
        NSString* gt = op(m, T4(1, NH, HD, S), @"slice_by_index", [NSString stringWithFormat:@"x = %@, begin = %@, end = %@", qg, CI(m, 0, 0, HD, 0), CI(m, 1, NH, 2 * HD, S)]);
        NSString* qn = rms(g, q, (int[]){1, NH, HD, S}, 2, gamma_of(g, gam(b, "q")), nil);
        [outs addObject:opv(m, @"out_q", T4(1, NH * HD, 1, S), @"reshape", [NSString stringWithFormat:@"x = %@, shape = %@", qn, CI(m, 1, NH * HD, 1, S)])];
        [outs addObject:opv(m, @"out_gate", T4(1, NH * HD, 1, S), @"reshape", [NSString stringWithFormat:@"x = %@, shape = %@", gt, CI(m, 1, NH * HD, 1, S)])];
        NSString* k = reshape(m, lin(g, mat(b, "k"), xn), 4, (int[]){1, NKV, HD, S});
        NSString* kn = rms(g, k, (int[]){1, NKV, HD, S}, 2, gamma_of(g, gam(b, "k")), nil);
        [outs addObject:opv(m, @"out_k", T4(1, NKV * HD, 1, S), @"reshape", [NSString stringWithFormat:@"x = %@, shape = %@", kn, CI(m, 1, NKV * HD, 1, S)])];
        NSString* v = lin(g, mat(b, "v"), xn);
        [outs addObject:opv(m, @"out_v", T4(1, NKV * HD, 1, S), @"identity", [NSString stringWithFormat:@"x = %@", v])];
    } else {
        for (int i = 0; i < b->nmat; i++) {
            const Mat* w = &b->mat[i];
            if (b->prev && i < 4) continue;  // o, gate, up, down
            [outs addObject:opv(m, [NSString stringWithFormat:@"out_%s", w->name], T4(1, w->N, 1, S), @"identity",
                                [NSString stringWithFormat:@"x = %@", lin(g, w, xn)])];
        }
    }
    [m appendFormat:@"    } -> (%@);\n}\n", [outs componentsJoinedByString:@", "]];
    return m;
}

// ---- block runs ----

static uint64_t g_rng = 0x9E3779B97F4A7C15;
static float frand(void) {  // deterministic [-1, 1): the same inputs in every run and route
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (float)(g_rng >> 40) / (float)(1 << 23) - 1.0f;
}

// System-wide wired memory (the ANE's weights are wired by the kernel; aned's own memory isn't readable without root
// beyond its RSS), this process's footprint, aned's RSS
static void mem(const char* when) {
    vm_statistics64_data_t v;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &n);
    task_vm_info_data_t t;
    mach_msg_type_number_t tn = TASK_VM_INFO_COUNT;
    task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&t, &tn);
    long rss = 0;
    FILE* f = popen("ps -o rss= -p $(pgrep -x aned)", "r");
    if (f) { if (fscanf(f, "%ld", &rss) != 1) rss = 0; pclose(f); }
    io_registry_entry_t root = IORegistryGetRootEntry(kIOMainPortDefault);
    NSDictionary* io = CFBridgingRelease(IORegistryEntryCreateCFProperty(root, CFSTR("IOKitDiagnostics"), kCFAllocatorDefault, 0));
    IOObjectRelease(root);
    double pg = vm_page_size / 1e9;
    printf("  mem %-9s wired %.2f, IOKit pageable %.2f, anonymous %.2f, file-backed %.2f GB (system); this process %.2f GB, aned RSS %.2f GB\n",
           when, v.wire_count * pg, [io[@"Pageable allocation"] doubleValue] / 1e9, v.internal_page_count * pg,
           v.external_page_count * pg, t.phys_footprint / 1e9, rss / 1e6);
    fflush(stdout);
}

static int cmpd(const void* a, const void* b) { double x = *(double*)a, y = *(double*)b; return (x > y) - (x < y); }

// Core ML's block (ane.py build) on the same inputs: x / o from the dense [C][S] activations, weights dequantized as
// the GPU does, gammas as fp16. Fills outs[name] = dense [C][S] (transposed from Core ML's [S, C]).
static NSDictionary* coreml_outputs(const Block* b, int S, const float* x, const float* o) {
    NSString* dir = [NSString stringWithFormat:@"%@/shared_S%d/%s", COREML, S, b->kind];
    MLModelConfiguration* config = [MLModelConfiguration new];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    NSError* e = nil;
    double t0 = now_ms();
    MLModel* model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:[dir stringByAppendingPathComponent:@"model.mlmodelc"]] configuration:config error:&e];
    if (!model) { fprintf(stderr, "Core ML %s: %s\n", dir.UTF8String, e.description.UTF8String); return nil; }
    printf("  Core ML load %.0f ms\n", now_ms() - t0);
    NSMutableDictionary* feats = [NSMutableDictionary dictionary];
    NSDictionary* inputs = model.modelDescription.inputDescriptionsByName;
    for (NSString* name in inputs) {
        NSArray* shape = ((MLFeatureDescription*)inputs[name]).multiArrayConstraint.shape;
        int rows = [shape[0] intValue], cols = [shape[1] intValue];
        MLMultiArray* a = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat16 error:&e];
        _Float16* p = a.dataPointer;
        size_t rs = [a.strides[0] unsignedLongValue];
        const char* n = name.UTF8String;
        if (!strcmp(n, "x") || !strcmp(n, "o")) {
            const float* v = n[0] == 'x' ? x : o;
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++) p[r * rs + c] = (_Float16)v[(size_t)c * S + r];
        } else if (n[0] == 'w') {
            for (int r = 0; r < rows; r++) dequant_row(mat(b, n + 2), r, p + r * rs);
        } else {
            const Gamma* gm = gam(b, n + 2);
            const uint16_t* v = tensor(gm->layer, gm->tensor);
            for (int c = 0; c < cols; c++) p[c] = (_Float16)bf16(v[c]);
        }
        feats[name] = a;
    }
    MLDictionaryFeatureProvider* in = [[MLDictionaryFeatureProvider alloc] initWithDictionary:feats error:&e];
    t0 = now_ms();
    id<MLFeatureProvider> res = [model predictionFromFeatures:in error:&e];
    if (!res) { fprintf(stderr, "Core ML predict: %s\n", e.description.UTF8String); return nil; }
    printf("  Core ML first predict %.0f ms\n", now_ms() - t0);
    NSDictionary* io = [NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"io.json"]] options:0 error:nil][@"outputs"];
    NSMutableDictionary* outs = [NSMutableDictionary dictionary];
    for (NSString* name in io) {
        MLMultiArray* a = [res featureValueForName:name].multiArrayValue;
        int rows = [a.shape[0] intValue], cols = [a.shape[1] intValue];
        size_t rs = [a.strides[0] unsignedLongValue];
        NSMutableData* d = [NSMutableData dataWithLength:(size_t)rows * cols * 4];
        float* v = d.mutableBytes;
        const _Float16* p = a.dataPointer;
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++) v[(size_t)c * rows + r] = (float)p[r * rs + c];
        outs[io[name]] = d;
    }
    return outs;
}

// One block: build its MIL (route), compile + load, fill inputs (the same in every run), time `iters` evals, then
// compare each output with Core ML's (compare) and with the saved outputs of the fp16-baked route (q4).
static int run_block1(int layer, int S, Route route, bool compare, int iters, Ane** keep);
static int run_block(int layer, int S, Route route, bool compare, int iters, Ane** keep) {
    @autoreleasepool { return run_block1(layer, S, route, compare, iters, keep); }
}
static int run_block1(int layer, int S, Route route, bool compare, int iters, Ane** keep) {
    if (!weights_open()) { fprintf(stderr, "no weights cache at %s\n", WEIGHTS.UTF8String); return 1; }
    Block b = block_of(layer);
    double flops = 0;
    for (int i = 0; i < b.nmat; i++) flops += 2.0 * b.mat[i].N * b.mat[i].K * S;
    mem("before");
    NSMutableData* blob = [[NSMutableData alloc] init];
    double t0 = now_ms();
    NSString* mil;
    @autoreleasepool { mil = block_mil(&b, S, route, blob); }
    printf("%s S=%d %s (layer %d): MIL %zu KB, blob %.1f MB, built in %.0f ms\n", b.kind, S, kRoute[route], layer,
           mil.length / 1024, blob.length / 1e6, now_ms() - t0);
    fflush(stdout);
    t0 = now_ms();
    Ane* k = ane_load(mil, blob);
    if (!k) return 1;
    blob = nil;
    printf("  ane_load %.0f ms in all (hash, write the files, compile or find it cached, load)\n", now_ms() - t0);
    printf("  compile %.0f ms%s, load %.0f ms, %d inputs, %d outputs\n", k->compile_ms, k->cached ? " (cached)" : "", k->load_ms, k->nin, k->nout);
    mem("loaded");
    g_rng = 0x9E3779B97F4A7C15;
    float* x = malloc((size_t)H * S * 4);
    float* o = malloc((size_t)ODIM * S * 4);
    for (size_t i = 0; i < (size_t)H * S; i++) x[i] = frand();
    for (size_t i = 0; i < (size_t)ODIM * S; i++) o[i] = frand();
    if (!ane_put(k, "x", x) || (b.prev && !ane_put(k, "o", o))) { fprintf(stderr, "no input x / o\n"); return 1; }
    if (route == W_INPUT) {
        for (int i = 0; i < b.nmat; i++) {
            int j = ane_find(k->in_attr, k->nin, [NSString stringWithFormat:@"w_%s", b.mat[i].name].UTF8String);
            if (j < 0) { fprintf(stderr, "no input w_%s\n", b.mat[i].name); return 1; }
            uint8_t* base = IOSurfaceGetBaseAddress(k->in[j]);
            for (int r = 0; r < b.mat[i].N; r++) dequant_row(&b.mat[i], r, (_Float16*)(base + ane_offset(k->in_attr[j], 0, r, 0)));
        }
        for (int i = 0; i < b.ng; i++) {
            float* v = malloc(b.g[i].C * 4);
            const uint16_t* p = tensor(b.g[i].layer, b.g[i].tensor);
            for (int c = 0; c < b.g[i].C; c++) v[c] = bf16(p[c]);
            bool ok = ane_put(k, [NSString stringWithFormat:@"g_%s", b.g[i].name].UTF8String, v);
            free(v);
            if (!ok) { fprintf(stderr, "no input g_%s\n", b.g[i].name); return 1; }
        }
    }
    double t[64];
    iters = MIN(iters, 61);
    for (int it = 0; it < 3 + iters; it++) {
        double t1 = now_ms();
        if (!ane_eval(k)) return 1;
        if (it >= 3) t[it - 3] = now_ms() - t1;
    }
    mem("evaluated");
    qsort(t, iters, sizeof(double), cmpd);
    printf("  eval %.2f ms (median of %d, min %.2f), %.2f TFLOPS\n", t[iters / 2], iters, t[0], flops / t[iters / 2] / 1e9);
    fflush(stdout);
    NSDictionary* ref = compare ? coreml_outputs(&b, S, x, o) : nil;
    int bad = compare && !ref;
    for (int i = 0; i < k->nout; i++) {
        NSString* name = [k->out_attr[i][@"Name"] stringByReplacingOccurrencesOfString:@"@output" withString:@""];
        NSString* field = [name substringFromIndex:4];
        size_t n = [k->out_attr[i][@"Channels"] unsignedLongValue] * [k->out_attr[i][@"Width"] unsignedLongValue];
        NSMutableData* got = [NSMutableData dataWithLength:n * 4];
        ane_get(k, name.UTF8String, got.mutableBytes);
        NSString* save = [NSString stringWithFormat:@"/Volumes/T5/cache/mllm/ane-a1/out_L%d_S%d_%s_%@.bin", layer, S, kRoute[route], field];
        [got writeToFile:save atomically:NO];
        printf("  %-5s", field.UTF8String);
        if (ref[field]) {  // the same graph, lowered the same: any difference fails
            double e = rel_err(got.bytes, [ref[field] bytes], n), c = cosine(got.bytes, [ref[field] bytes], n);
            printf("  vs Core ML: rel err %.2e cos %.6f%s", e, c, e > 0 ? "  FAIL (not bit-identical)" : "");
            bad |= e > 0;
        } else if (compare) {
            printf("  FAIL: no Core ML output for it");
            bad = 1;
        }
        if (route == W_Q4) {
            NSData* f = [NSData dataWithContentsOfFile:[save stringByReplacingOccurrencesOfString:@"_q4_" withString:@"_fp16_"]];
            if (f.length == n * 4) printf("  vs fp16 baked: rel err %.2e cos %.6f", rel_err(got.bytes, f.bytes, n), cosine(got.bytes, f.bytes, n));
        }
        printf("\n");
    }
    fflush(stdout);
    free(x); free(o);
    if (keep) { *keep = k; return bad; }
    ane_free(k);
    mem("unloaded");
    return bad;
}

// The q4 route's weights, checked on the CPU: the weight the block computes with, fp16 scale x q (grouped conv) +
// fp16 bias (block-sum conv), equals MLX's dequant bf16 scale x q + bf16 bias exactly in fp32 (as MLX's quantized
// matmul uses it, unrounded), for every element of every matrix of the given layers' blocks; and every scale and
// bias in all 64 layers converts bf16 -> fp16 exactly.
// Two functions (S 32 and S 64) in one program, run by procedure index: one program can serve both chunk sizes. Each
// procedure has its own NetworkStatusList entry, and the request's input / output indices are the symbol indices
// ANEFModelProcedures lists for it (procedure 1's x is symbol 1, not 0), else eval fails.
static int procedures(void) {
    NSMutableString* m = mil_begin();
    int Ss[2] = {32, 64};
    for (int f = 0; f < 2; f++)
        [m appendFormat:@"    func f%d<ios18>(%@ x) {\n        fp16 c = const()[name = string(\"c\"), val = fp16(%d.0)];\n"
                         "        %@ y = mul(x = x, y = c)[name = string(\"y\")];\n    } -> (y);\n", f, T4(1, 64, 1, Ss[f]), f + 2, T4(1, 64, 1, Ss[f])];
    [m appendString:@"}\n"];
    Ane* k = ane_load(m, nil);  // binds procedure 0's request; procedure 1's is made below
    if (!k) return 1;
    NSDictionary* attrs = ((id(*)(id, SEL))objc_msgSend)(k->model, @selector(modelAttributes));
    NSArray *nets = attrs[@"NetworkStatusList"], *procs = attrs[@"ANEFModelDescription"][@"ANEFModelProcedures"];
    Class IO = NSClassFromString(@"_ANEIOSurfaceObject");
    int bad = nets.count != 2;
    for (int p = 0; p < (int)nets.count; p++) {
        NSDictionary *li = nets[p][@"LiveInputList"][0], *lo = nets[p][@"LiveOutputList"][0];
        IOSurfaceRef in = surface([li[@"BatchStride"] unsignedLongValue]), out = surface([lo[@"BatchStride"] unsignedLongValue]);
        size_t W = [li[@"Width"] unsignedLongValue];
        float* x = malloc(64 * W * 4), *y = malloc(64 * W * 4);
        for (size_t i = 0; i < 64 * W; i++) x[i] = urand();
        ane_io(li, in, x, true);
        id req = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(NSClassFromString(@"_ANERequest"),
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            @[((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(IO, @selector(objectWithIOSurface:), in)], procs[p][@"ANEFModelInputSymbolIndexArray"],
            @[((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(IO, @selector(objectWithIOSurface:), out)], procs[p][@"ANEFModelOutputSymbolIndexArray"],
            nil, nil, @(p));
        NSError* e = nil;
        bool ok = ((BOOL(*)(id, SEL, unsigned, id, id, NSError**))objc_msgSend)(k->model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, req, &e);
        ane_io(lo, out, y, false);
        double err = 0;
        for (size_t i = 0; i < 64 * W; i++) err = fmax(err, fabs(y[i] - (p + 2) * x[i]));
        printf("procedure %d (S %zu): eval %s, max err %.2g\n", p, W, ok ? "ok" : e.description.UTF8String, err);
        bad |= !ok || err > 1e-2;
        free(x); free(y);
        CFRelease(in); CFRelease(out);
    }
    ane_free(k);
    printf(bad ? "FAIL\n" : "PASS\n");
    return bad;
}

// How many distinct programs one process can compile and load: tiny conv programs, each with its own constant (so no
// cache hits), kept loaded (keep) or unloaded after each (free). Stops at the first failure.
static int limit(int n, bool keep) {
    Ane** ks = calloc(n, sizeof(Ane*));
    uint32_t salt = arc4random();
    int i = 0;
    double t0 = now_ms();
    for (; i < n; i++) {
        @autoreleasepool {
            NSMutableString* m = mil_begin();
            [m appendFormat:@"    func main<ios18>(%@ x) {\n", T4(1, 64, 1, 64)];
            NSString* y = op(m, T4(1, 64, 1, 64), @"mul", [NSString stringWithFormat:@"x = x, y = %@",
                             cst(m, @"fp16", [NSString stringWithFormat:@"%a", 1.0 + (salt % 1000) * 1e-3 + i * 1e-6])]);
            [m appendFormat:@"    } -> (%@);\n}\n", y];
            if (!(ks[i] = ane_load(m, nil))) break;
            if (!keep) ane_free(ks[i]), ks[i] = NULL;
        }
    }
    printf("%s: %d of %d programs compiled and loaded (%.0f ms each)\n", keep ? "kept loaded" : "unloaded after each", i, n,
           (now_ms() - t0) / (i ? i : 1));
    for (int j = 0; j < n; j++) ane_free(ks[j]);
    free(ks);
    return i < n;
}

static int q4check(int n, char** layers) {
    if (!weights_open()) { fprintf(stderr, "no weights cache at %s\n", WEIGHTS.UTF8String); return 1; }
    size_t inexact = 0, total = 0, tiny = 0;
    double worst = 0, largest = 0;
    for (int l = 0; l < 64; l++) {
        Block b = block_of(l);
        for (int i = 0; i < b.nmat; i++)
            for (int t = 0; t < 2; t++) {
                const uint16_t* v = tensor(b.mat[i].layer, [b.mat[i].tensor stringByAppendingString:t ? @".biases" : @".scales"]);
                for (size_t j = 0; j < (size_t)b.mat[i].N * b.mat[i].K / 64; j++, total++) {
                    float f = bf16(v[j]), h = (float)(_Float16)f;
                    if (h == f) continue;
                    inexact++, worst = fmax(worst, fabs(h - f)), largest = fmax(largest, fabs(f));
                    tiny += fabs(f) < 0x1p-14;
                    if (inexact <= 3) printf("  layer %d %s %s: %g -> %g\n", b.mat[i].layer, b.mat[i].tensor.UTF8String, t ? "bias" : "scale", f, h);
                }
            }
    }
    printf("scales and biases, 64 layers: %zu of %zu not exact in fp16 (%zu below fp16's normal range; largest such value "
           "%.3g, largest error %.3g)\n", inexact, total, tiny, largest, worst);
    int bad = inexact > tiny;  // fp16 subnormal scales: recorded, the limit of fp16 scales
    for (int a = 0; a < n; a++) {
        Block b = block_of(atoi(layers[a]));
        size_t diff = 0, count = 0;
        for (int i = 0; i < b.nmat; i++) {
            const Mat* w = &b.mat[i];
            int K = w->K, B = K / 64;
            const uint32_t* q = tensor(w->layer, [w->tensor stringByAppendingString:@".weight"]);
            const uint16_t* s = tensor(w->layer, [w->tensor stringByAppendingString:@".scales"]);
            const uint16_t* z = tensor(w->layer, [w->tensor stringByAppendingString:@".biases"]);
            for (int co = 0; co < w->N; co += 4096) {
                int np = MIN(4096, w->N - co);
                _Float16* bias = malloc((size_t)np * B * 2);
                q4_bias(w, co, np, bias);
                for (int ci = 0; ci < K; ci += 1024) {
                    int kp = MIN(1024, K - ci);
                    uint8_t* data = malloc((size_t)kp / 64 * np * 32);
                    _Float16* scale = malloc((size_t)kp / 64 * np * 2);
                    q4_piece(w, co, np, ci, kp, data, scale);
                    for (int r = 0; r < np; r++)
                        for (int k = 0; k < kp; k++, count++) {
                            size_t o = co + r, in = ci + k, row = (size_t)(k / 64) * np + r;
                            float ane = (float)scale[row] * (float)((data[row * 32 + (k % 64) / 2] >> (4 * (k & 1))) & 15) +
                                        (float)bias[(size_t)r * B + in / 64];
                            float mlx = bf16(s[o * B + in / 64]) * (float)((q[(o * K + in) / 8] >> (4 * (in % 8))) & 15) + bf16(z[o * B + in / 64]);
                            diff += ane != mlx;
                        }
                    free(data); free(scale);
                }
                free(bias);
            }
        }
        printf("%s (layer %s): %zu of %zu weights differ from MLX's dequant\n", b.kind, layers[a], diff, count);
        bad |= diff > 0;
    }
    printf(bad ? "FAIL\n" : "PASS\n");
    return bad;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc > 1 && !strcmp(argv[1], "multi")) return multi();
        if (argc > 1 && !strcmp(argv[1], "q4check")) return q4check(argc - 2, argv + 2);
        if (argc > 1 && !strcmp(argv[1], "procedures")) return procedures();
        if (argc > 3 && !strcmp(argv[1], "limit")) return limit(atoi(argv[2]), !strcmp(argv[3], "keep"));
        if (argc > 4 && !strcmp(argv[1], "block")) {  // block S route layer... [-c] [-n iters]
            int S = atoi(argv[2]), bad = 0, iters = 11;
            Route r = !strcmp(argv[3], "fp16") ? W_FP16 : !strcmp(argv[3], "q4") ? W_Q4 : W_INPUT;
            bool compare = false;
            for (int i = 4; i < argc; i++) {
                if (!strcmp(argv[i], "-c")) compare = true;
                else if (!strcmp(argv[i], "-n")) iters = atoi(argv[++i]);
            }
            for (int i = 4; i < argc; i++) {
                if (!strcmp(argv[i], "-n")) i++;
                else if (strcmp(argv[i], "-c")) bad |= run_block(atoi(argv[i]), S, r, compare, iters, NULL);
            }
            return bad;
        }
        if (argc > 4 && !strcmp(argv[1], "hold")) {  // hold S route layer...: all loaded at once, for the memory they take
            int S = atoi(argv[2]), n = 0;
            Route r = !strcmp(argv[3], "fp16") ? W_FP16 : !strcmp(argv[3], "q4") ? W_Q4 : W_INPUT;
            Ane* ks[64];
            mem("start");
            for (int i = 4; i < argc && n < 64; i++)
                if (run_block(atoi(argv[i]), S, r, false, 1, &ks[n])) return 1;
                else n++;
            mem("all loaded");
            for (int i = 0; i < n; i++) ane_free(ks[i]);
            mem("all freed");
            return 0;
        }
        fprintf(stderr, "usage: see the header\n");
        return 2;
    }
}
