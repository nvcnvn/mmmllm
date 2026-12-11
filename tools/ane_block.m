// The 27B's ANE block through the private AppleNeuralEngine framework (docs/ane-private.md, target-qwen4.md §A1).
// The runtime (ane_load / ane_eval / ane_put / ane_get) and the MIL emitter are plain C functions over ObjC, kept
// liftable into src/ (A2).
// Build: xcrun clang -O2 -fobjc-arc -framework Foundation -framework IOSurface -ldl -o ane_block tools/ane_block.m
// Run:   ./ane_block multi          3 inputs (two [1, C, 1, S] and a 2-D weight), 3 outputs, vs the CPU
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <objc/message.h>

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
    a->dir = [NSTemporaryDirectory() stringByAppendingPathComponent:((id(*)(id, SEL))objc_msgSend)(a->model, @selector(hexStringIdentifier))];
    NSFileManager* fm = NSFileManager.defaultManager;
    [fm createDirectoryAtPath:[a->dir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
    [text writeToFile:[a->dir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    [blob writeToFile:[a->dir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
    NSError* e = nil;
    double t0 = now_ms();
    bool ok = ((BOOL(*)(id, SEL, unsigned, id, NSError**))objc_msgSend)(a->model, @selector(compileWithQoS:options:error:), 21, @{}, &e);
    a->compile_ms = now_ms() - t0;
    ok = ok && ((BOOL(*)(id, SEL, unsigned, id, NSError**))objc_msgSend)(a->model, @selector(loadWithQoS:options:error:), 21, @{}, &e);
    a->load_ms = now_ms() - t0 - a->compile_ms;
    if (!ok) { fprintf(stderr, "compile/load: %s\n", e.description.UTF8String); ane_free(a); return NULL; }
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

static NSMutableString* mil_begin(void) {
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

// Next value name, "v<n>"
static NSString* fresh(void) {
    static int n;
    return [NSString stringWithFormat:@"v%d", n++];
}

// A const: `type name = const()[name = string("name"), val = type(literal)]`, e.g. ("bool", "true"),
// ("tensor<int32, [2]>", "[1, 1]").
static NSString* cst(NSMutableString* m, NSString* type, NSString* literal) {
    NSString* v = fresh();
    [m appendFormat:@"        %@ %@ = const()[name = string(\"%@\"), val = %@(%@)];\n", type, v, v, type, literal];
    return v;
}

// An op: `type name = op(args)[name = string("name")]`
static NSString* op(NSMutableString* m, NSString* type, NSString* name, NSString* args) {
    NSString* v = fresh();
    [m appendFormat:@"        %@ %@ = %@(%@)[name = string(\"%@\")];\n", type, v, name, args, v];
    return v;
}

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

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc > 1 && !strcmp(argv[1], "multi")) return multi();
        fprintf(stderr, "usage: see the header\n");
        return 2;
    }
}
