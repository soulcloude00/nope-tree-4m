// Four matrix rows share each vector load. Dimensions are checked in the worker.
// No imports, allocation, threading or network. All operands stay in local memory.
typedef float four __attribute__((vector_size(16),aligned(4)));

static inline float sum(four v) {
    return (v[0]+v[1])+(v[2]+v[3]);
}

void project(const float *restrict w, const float *restrict x, float *restrict y,
             unsigned int rows, unsigned int cols) {
    const four *v = (const four *)x;
    unsigned n = cols/4;
    for (unsigned row=0; row<rows; row+=4) {
        const four *m = (const four *)(w+row*cols);
        four a={0}, b={0}, c={0}, d={0};
        four e={0}, f={0}, g={0}, h={0};
        for (unsigned k=0; k<n; k+=2) {
            four first=v[k], second=v[k+1];
            a += first*m[k];
            b += first*m[k+n];
            c += first*m[k+2*n];
            d += first*m[k+3*n];
            e += second*m[k+1];
            f += second*m[k+1+n];
            g += second*m[k+1+2*n];
            h += second*m[k+1+3*n];
        }
        y[row]   = sum(a+e);
        y[row+1] = sum(b+f);
        y[row+2] = sum(c+g);
        y[row+3] = sum(d+h);
    }
}
