// ANE weight-read bandwidth through the private AppleNeuralEngine framework (no Core ML).
// A chain of L baked 1x1 convs (C x C) with ReLU between (so the compiler can't fold the linear chain) on an fp16
// [1, C, 1, S] input. Weights: fp16, int8 (constexpr_affine_dequantize) or u4 (uint4 + per-row fp16 scale and uint4
// zero point, constexpr_blockwise_shift_scale). Time per eval vs weight bytes gives the read rate; every
// run checks the ANE's output against the CPU (rel err column).
// API usage follows github.com/maderix/ANE (training/ane_runtime.h), with full MILBlob chunk headers.
// Build: xcrun clang -O2 -fobjc-arc -framework Foundation -framework IOSurface -ldl -o ane_private_bw tools/ane_private_bw.m
// Run:   ./ane_private_bw                       sweep
//        ./ane_private_bw C L S fp16|int8|u4 [N]  one point; N models evaluated concurrently (aggregate GB/s)
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <objc/message.h>

enum { FP16, INT8, U4 };
static const char* kName[] = {"fp16", "int8", "u4"};

static double now_ms(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e6;
}

static float urand(void) { return (float)arc4random_uniform(2001) / 1000.0f - 1.0f; }

// Core ML's weight blob (MILBlob v2): 64-byte file header {u32 count, u32 version 2}, then per tensor a 64-byte chunk
// header {u32 sentinel 0xDEADBEEF, u32 dtype (1 fp16, 4 int8, 11 uint4), u64 bytes, u64 absolute data offset} and
// the data, 64-byte aligned. Without bytes and offset the compiler reads the header as weights (maderix/ANE's
// blobs leave them out).
typedef struct { NSMutableData* d; uint32_t count; } Blob;
static size_t blob_add(Blob* b, uint32_t dtype, size_t bytes, void** data) {
    if (!b->d) b->d = [NSMutableData dataWithLength:64];
    size_t at = b->d.length;
    [b->d increaseLengthBy:64 + ((bytes + 63) & ~(size_t)63)];
    uint8_t* h = (uint8_t*)b->d.mutableBytes + at;
    *(uint32_t*)h = 0xDEADBEEF; *(uint32_t*)(h + 4) = dtype; *(uint64_t*)(h + 8) = bytes; *(uint64_t*)(h + 16) = at + 64;
    *(uint32_t*)b->d.mutableBytes = ++b->count; ((uint8_t*)b->d.mutableBytes)[4] = 2;
    *data = h + 64;
    return at;  // BLOBFILE offset = the chunk header
}

typedef struct {
    int C, L, S, type;
    id model, req;
    IOSurfaceRef in, out;
    size_t plane;   // fp16 elements per channel in the surfaces (padded to 64 bytes)
    float* W;       // dequantized weights, L x C x C, for the CPU check
    NSString* dir;
} Kernel;

static NSString* blobfile(size_t off) {
    return [NSString stringWithFormat:@"BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu))", off];
}

static Kernel* build(int C, int L, int S, int type) {
    Kernel* k = calloc(1, sizeof(Kernel));
    *k = (Kernel){C, L, S, type};
    k->W = malloc(sizeof(float) * L * C * C);
    Blob b = {0};
    NSMutableString* m = [NSMutableString stringWithString:
        @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n"];
    [m appendFormat:@"    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n", C, S];
    [m appendString:
        @"        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
        @"        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
        @"        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        @"        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
        @"        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"];
    float amp = sqrtf(6.0f / C), q8 = amp / 127.0f;  // He-uniform: activations keep their scale through conv + ReLU
    NSString* prev = @"x";
    for (int l = 0; l < L; l++) {
        float* W = k->W + (size_t)l * C * C;
        size_t n = (size_t)C * C;
        void* p;
        if (type == FP16) {
            size_t off = blob_add(&b, 1, n * 2, &p);
            for (size_t j = 0; j < n; j++) W[j] = (float)(((_Float16*)p)[j] = (_Float16)(amp * urand()));
            [m appendFormat:@"        tensor<fp16, [%d, %d, 1, 1]> W%d = const()[name = string(\"W%d\"), val = tensor<fp16, [%d, %d, 1, 1]>(%@)];\n",
                             C, C, l, l, C, C, blobfile(off)];
        } else if (type == INT8) {
            size_t off = blob_add(&b, 4, n, &p);
            for (size_t j = 0; j < n; j++) W[j] = q8 * (((int8_t*)p)[j] = (int8_t)((int)arc4random_uniform(255) - 127));
            [m appendFormat:@"        tensor<fp16, [%d, %d, 1, 1]> W%d = constexpr_affine_dequantize()[axis = int32(0), name = string(\"W%d\"), "
                             "quantized_data = tensor<int8, [%d, %d, 1, 1]>(%@), scale = fp16(%a), zero_point = int8(0)];\n",
                             C, C, l, l, C, C, blobfile(off), q8];
        } else {
            // One scale and uint4 zero point per output row: the finest blockwise form the ANE compiler accepts
            // (per-64 blocks like MLX's, or fp16 offsets, fail ANECCompile).
            size_t od = blob_add(&b, 11, n / 2, &p);
            uint8_t* q = p;
            for (size_t j = 0; j < n / 2; j++)  // low nibble first; 1..15 around zero point 8 = zero-mean (else a ReLU chain blows up)
                q[j] = (uint8_t)(1 + arc4random_uniform(15)) | (uint8_t)((1 + arc4random_uniform(15)) << 4);
            size_t os = blob_add(&b, 1, (size_t)C * 2, &p);
            _Float16* sc = p;
            size_t oz = blob_add(&b, 11, (size_t)C / 2, &p);
            uint8_t* z = p;
            for (int o = 0; o < C; o++) sc[o] = (_Float16)(amp / 7.5f * (0.75f + 0.25f * (urand() + 1)));
            for (int o = 0; o < C / 2; o++) z[o] = 8 | 8 << 4;
            for (size_t j = 0; j < n; j++) {
                size_t o = j / C;
                W[j] = (float)sc[o] * (float)(((q[j / 2] >> (4 * (j & 1))) & 15) - ((z[o / 2] >> (4 * (o & 1))) & 15));
            }
            [m appendFormat:@"        tensor<fp16, [%d, %d, 1, 1]> W%d = constexpr_blockwise_shift_scale(data = tensor<uint4, [%d, %d, 1, 1]>(%@), "
                             "offset = tensor<uint4, [%d, 1, 1, 1]>(%@), scale = tensor<fp16, [%d, 1, 1, 1]>(%@))[name = string(\"W%d\")];\n",
                             C, C, l, C, C, blobfile(od), C, blobfile(oz), C, blobfile(os), l];
        }
        [m appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> c%d = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W%d, x = %@)[name = string(\"c%d\")];\n",
                         C, S, l, l, prev, l];
        prev = [NSString stringWithFormat:@"c%d", l];
        if (l < L - 1) {
            [m appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> r%d = relu(x = c%d)[name = string(\"r%d\")];\n", C, S, l, l, l];
            prev = [NSString stringWithFormat:@"r%d", l];
        }
    }
    [m appendFormat:@"    } -> (%@);\n}\n", prev];

    NSError* e = nil;
    NSData* text = [m dataUsingEncoding:NSUTF8StringEncoding];
    id desc = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(NSClassFromString(@"_ANEInMemoryModelDescriptor"),
        @selector(modelWithMILText:weights:optionsPlist:), text, @{@"@model_path/weights/weight.bin" : @{@"offset" : @0, @"data" : b.d}}, nil);
    if (!desc) { fprintf(stderr, "descriptor refused\n"); return NULL; }
    k->model = ((id(*)(Class, SEL, id))objc_msgSend)(NSClassFromString(@"_ANEInMemoryModel"), @selector(inMemoryModelWithDescriptor:), desc);
    k->dir = [NSTemporaryDirectory() stringByAppendingPathComponent:((id(*)(id, SEL))objc_msgSend)(k->model, @selector(hexStringIdentifier))];
    NSFileManager* fm = NSFileManager.defaultManager;
    [fm createDirectoryAtPath:[k->dir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
    [text writeToFile:[k->dir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    [b.d writeToFile:[k->dir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
    if (!((BOOL(*)(id, SEL, unsigned, id, NSError**))objc_msgSend)(k->model, @selector(compileWithQoS:options:error:), 21, @{}, &e) ||
        !((BOOL(*)(id, SEL, unsigned, id, NSError**))objc_msgSend)(k->model, @selector(loadWithQoS:options:error:), 21, @{}, &e)) {
        fprintf(stderr, "compile/load C=%d L=%d S=%d %s: %s\n", C, L, S, kName[type], e.description.UTF8String);
        [fm removeItemAtPath:k->dir error:nil];
        return NULL;
    }
    // Each channel's plane is padded (to 64 bytes): size the surfaces from the load reply.
    NSDictionary* live = ((NSDictionary*)((id(*)(id, SEL))objc_msgSend)(k->model, @selector(modelAttributes)))[@"NetworkStatusList"][0];
    k->plane = [live[@"LiveInputList"][0][@"PlaneStride"] unsignedLongValue] / 2;
    size_t bin = [live[@"LiveInputList"][0][@"BatchStride"] unsignedLongValue], bout = [live[@"LiveOutputList"][0][@"BatchStride"] unsignedLongValue];
    k->in = IOSurfaceCreate((__bridge CFDictionaryRef) @{(id)kIOSurfaceWidth : @(bin), (id)kIOSurfaceHeight : @1, (id)kIOSurfaceBytesPerElement : @1,
        (id)kIOSurfaceBytesPerRow : @(bin), (id)kIOSurfaceAllocSize : @(bin), (id)kIOSurfacePixelFormat : @0});
    k->out = IOSurfaceCreate((__bridge CFDictionaryRef) @{(id)kIOSurfaceWidth : @(bout), (id)kIOSurfaceHeight : @1, (id)kIOSurfaceBytesPerElement : @1,
        (id)kIOSurfaceBytesPerRow : @(bout), (id)kIOSurfaceAllocSize : @(bout), (id)kIOSurfacePixelFormat : @0});
    _Float16* x = IOSurfaceGetBaseAddress(k->in);
    for (size_t i = 0; i < bin / 2; i++) x[i] = (_Float16)urand();
    Class IO = NSClassFromString(@"_ANEIOSurfaceObject");
    k->req = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(NSClassFromString(@"_ANERequest"),
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        @[((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(IO, @selector(objectWithIOSurface:), k->in)], @[ @0 ],
        @[((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(IO, @selector(objectWithIOSurface:), k->out)], @[ @0 ], nil, nil, @0);
    return k;
}

static bool eval(Kernel* k) {
    NSError* e = nil;
    if (((BOOL(*)(id, SEL, unsigned, id, id, NSError**))objc_msgSend)(k->model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, k->req, &e))
        return true;
    fprintf(stderr, "eval: %s\n", e.description.UTF8String);
    return false;
}

static void release(Kernel* k) {
    NSError* e = nil;
    ((BOOL(*)(id, SEL, unsigned, NSError**))objc_msgSend)(k->model, @selector(unloadWithQoS:error:), 21, &e);
    CFRelease(k->in); CFRelease(k->out);
    [NSFileManager.defaultManager removeItemAtPath:k->dir error:nil];
    free(k->W);
    k->model = k->req = nil; k->dir = nil;
    free(k);
}

// Largest |ANE - CPU| over spatial column 0, relative to the largest |CPU| value.
static double check(Kernel* k) {
    int C = k->C;
    const _Float16 *x = IOSurfaceGetBaseAddress(k->in), *y = IOSurfaceGetBaseAddress(k->out);
    float *v = malloc(C * sizeof(float)), *u = malloc(C * sizeof(float));
    for (int c = 0; c < C; c++) v[c] = (float)x[c * k->plane];
    for (int l = 0; l < k->L; l++) {
        const float* W = k->W + (size_t)l * C * C;
        for (int o = 0; o < C; o++) {
            float acc = 0;
            for (int i = 0; i < C; i++) acc += W[(size_t)o * C + i] * v[i];
            u[o] = (l < k->L - 1 && acc < 0) ? 0 : acc;
        }
        float* t = v; v = u; u = t;
    }
    double err = 0, top = 0;
    for (int c = 0; c < C; c++) { err = fmax(err, fabs((double)y[c * k->plane] - v[c])); top = fmax(top, fabs(v[c])); }
    free(v); free(u);
    return top > 0 ? err / top : INFINITY;
}

static int cmp(const void* a, const void* b) { double x = *(double*)a, y = *(double*)b; return (x > y) - (x < y); }

static double weight_mb(int C, int L, int type) {
    double per = type == FP16 ? 2 : type == INT8 ? 1 : 0.5;  // u4: per-row scale / zero point not counted
    return per * C * C * L / 1e6;
}

// One point: n models of the same shape evaluated concurrently, 21 rounds after 3 warm-ups; median round time.
static void point(int C, int L, int S, int type, int n) {
    @autoreleasepool {
        Kernel* ks[16];
        for (int i = 0; i < n; i++)
            if (!(ks[i] = build(C, L, S, type))) {
                printf("%5d %4d %5d %-4s %2d %8.1f    FAIL\n", C, L, S, kName[type], n, weight_mb(C, L, type));
                for (int j = 0; j < i; j++) release(ks[j]);
                return;
            }
        enum { ITERS = 21 };
        double t[ITERS];
        __block bool ok = true;
        for (int it = 0; it < 3 + ITERS && ok; it++) {
            double t0 = now_ms();
            if (n == 1) ok = eval(ks[0]);
            else {
                Kernel** kp = ks;
                dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t i) { if (!eval(kp[i])) ok = false; });
            }
            if (it >= 3) t[it - 3] = now_ms() - t0;
        }
        double err = 0;
        for (int i = 0; i < n; i++) { err = fmax(err, check(ks[i])); release(ks[i]); }
        double mb = weight_mb(C, L, type) * n;
        if (!ok) { printf("%5d %4d %5d %-4s %2d %8.1f    EVAL FAIL\n", C, L, S, kName[type], n, mb); return; }
        qsort(t, ITERS, sizeof(double), cmp);
        double ms = t[ITERS / 2];
        printf("%5d %4d %5d %-4s %2d %8.1f %9.3f %7.1f %7.2f %8.1e\n", C, L, S, kName[type], n, mb, ms, mb / ms,
               2.0 * C * C * L * S * n / ms / 1e9, err);
        fflush(stdout);
    }
}

int main(int argc, char** argv) {
    if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW)) {
        fprintf(stderr, "no AppleNeuralEngine.framework\n");
        return 1;
    }
    printf("    C    L     S type  N  W (MB)  ms/eval    GB/s  TFLOPS  rel err\n");
    if (argc >= 5) {
        int type = !strcmp(argv[4], "int8") ? INT8 : !strcmp(argv[4], "u4") ? U4 : FP16;
        point(atoi(argv[1]), atoi(argv[2]), atoi(argv[3]), type, argc > 5 ? atoi(argv[5]) : 1);
        return 0;
    }
    // ponytail: ~40 compiles in one process, under the ~119-per-process compile limit; split runs if the sweep grows.
    int Ls[] = {2, 8, 32, 64, 128};  // C=1024 fp16: 4, 17, 67, 134, 268 MB (past any on-chip / system cache)
    int Ss[] = {1, 32, 64, 256};
    for (int t = 0; t < 2; t++)
        for (int s = 0; s < 4; s++)
            for (int l = 0; l < 5; l++) point(1024, Ls[l], Ss[s], t, 1);
    point(2048, 32, 1, FP16, 1);  // same 268 MB unsplit as 2048x2048
    point(2048, 32, 64, FP16, 1);
    return 0;
}
