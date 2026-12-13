// FP32 evaluation of a single CPU ByteLM stream with CBLAS. Use with inference.py.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

namespace {
using Byte = unsigned char;
enum Gate { Silu, Signed, Boundary, Normalized, Lattice, Sensitivity, Retuned };

// Matrices use the PyTorch linear layer's [out,in] row-major layout.
void linear(int n, int in, int out, const float *x, const float *w, float *y, float add=0) {
    if (n==1)
        cblas_sgemv(CblasRowMajor,CblasNoTrans,out,in,1,w,in,x,1,add,y,1);
    else
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,n,out,in,1,x,in,w,in,add,y,out);
}

void norm(int n, int d, const float *x, const float *w, float *y) {
    for (int t=0; t<n; ++t, x+=d, y+=d) {
        float squares = 0;
        for (int j=0; j<d; ++j) squares += x[j]*x[j];
        const float r = 1/std::sqrt(squares/d + 1e-5f);
        for (int j=0; j<d; ++j) y[j] = x[j]*r*w[j];
    }
}

float sigmoid(float x) { return 1/(1+std::exp(-x)); }

void mix(int n, int d, int mode, const float *v, const float *bias, float *h, float *out) {
    for (int t=0; t<n; ++t, v+=3*d, out+=d) {
        for (int j=0; j<d; ++j) {
            const float f = .5f+.5f*sigmoid(v[d+j]+bias[j]), g = v[2*d+j];
            const float s = mode>=Normalized ? std::sqrt((1-f)*(1+f)) : 1-f;
            if (mode==Retuned) {
                constexpr float a = .3563939586926006f;
                const float z = .5f*std::tanh(g), drive = s*std::sqrt(1-a*a)*v[j];
                const float left = h[j] = ((f+a)*h[j]+drive)/(1+a*f);
                const float right = h[d+j] = ((f-a)*h[d+j]+drive)/(1-a*f);
                const float scale = (1+a*a)*std::sqrt((1-a*a)*(1-z*z))/(1-a*a*z*z);
                out[j] = g*sigmoid(g)*scale*(.5f*(left+right)+.5f/a*z*(right-left));
                continue;
            }
            const float old = h[j];
            h[j] = f*old+s*v[j];
            float other = 0;
            if (mode==Boundary) {
                other = f*h[d+j]+s*v[j];
                h[d+j] = v[j];
            } else if (mode==Lattice || mode==Sensitivity) {
                other = f*v[j]-s*old;
                if (mode==Sensitivity) other = h[d+j] = f*h[d+j]+s*other;
            }
            const float gate = mode==Signed ? g : g*sigmoid(g);
            out[j] = gate*h[j]+(g-gate)*other;
        }
    }
}

void read(int n, int d, const Byte *hits, const float *const *w, float *x, float *tmp, float *z) {
    norm(n,d,x,w[1],tmp);
    linear(n,d,d,tmp,w[2],z);
    for (int t=0; t<n; ++t, x+=d, z+=d) {
        const int depth = hits[n+t];
        const float remote = hits[3*n+t]*.25f;
        if (!depth && !remote) continue;
        const float *local = w[5]+hits[t]*d, *far = w[5]+hits[2*n+t]*d;
        for (int j=0; j<d; ++j) {
            const float g = z[j]+w[3][j];
            const float a = depth ? sigmoid(g+w[4][depth*d+j])*local[j] : 0;
            const float b = remote ? sigmoid(g+w[4][3*d+j])*far[j] : 0;
            x[j] += a+remote*(b-a);
        }
    }
}
}  // namespace

// Wrapper validates every parameter, state and output shape. Scratch layout
// is [residual D, normalized D, mixer D, projections 4D] per segment.
extern "C" int byte_eval(const float *const *w, int count, int d, int layers, int mode,
                         const Byte *bytes, const Byte *hits, int n, int last,
                         float *state, float *x, float *out) {
    if (!w || !bytes || !hits || !state || !x || !out || d<=0 || d>8192 || n<=0 ||
        n>4096 || layers<=0 || layers>256 || mode<Silu || mode>Retuned || count!=8+7*layers)
        return 0;
    for (int t=0; t<n; ++t) if (hits[n+t]>3 || hits[3*n+t]>4) return 0;
    for (int t=0; t<n; ++t) std::memcpy(x+t*d,w[0]+bytes[t]*d,d*sizeof(float));
    float *tmp=x+n*d, *z=tmp+n*d, *wide=z+n*d;
    const int stride = (mode==Boundary || mode==Sensitivity || mode==Retuned ? 2 : 1)*d;
    for (int i=0; i<layers; ++i) {
        if (i==layers/2) read(n,d,hits,w,x,tmp,z);
        const float *const *b = w+8+7*i;
        norm(n,d,x,b[0],tmp);
        linear(n,d,3*d,tmp,b[1],wide);
        mix(n,d,mode,wide,b[2],state+i*stride,z);
        linear(n,d,d,z,b[3],x,1);
        norm(n,d,x,b[4],tmp);
        linear(n,d,4*d,tmp,b[5],wide);
        for (int t=0; t<n; ++t)
            for (int j=0; j<2*d; ++j) {
                const float a = wide[4*d*t+j];
                wide[2*d*t+j] = a*sigmoid(a)*wide[4*d*t+2*d+j];
            }
        linear(n,2*d,d,wide,b[6],x,1);
    }
    if (last) {
        x += (n-1)*d;
        n = 1;
    }
    norm(n,d,x,w[6],tmp);
    linear(n,d,256,tmp,w[7],out);
    return 1;
}

#ifdef __APPLE__
// Optional, per calling thread. The benchmark restores the previous choice.
extern "C" int byte_threads(int setting) {
    if (__builtin_available(macOS 15.0, *)) {
        const auto old = BLASGetThreading();
        if (BLASSetThreading(setting ? BLAS_THREADING_SINGLE_THREADED :
                                       BLAS_THREADING_MULTI_THREADED)==0) return int(old);
    }
    return -1;
}
#endif
