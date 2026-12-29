// Double-precision Chebyshev template comparisons.
// Each warp evaluates disjoint rows of the strict upper triangle.
// The calling code removes invalid starts before passing templates here.
extern "C" __global__ void compare_templates(const double *data, const int *starts,
        const double *radii, double *result, int fuzzy) {
    int sample = blockIdx.x;
    int first = starts[sample];
    int n = starts[sample+1] - first;
    const double *x = data + 3*(long long)first;
    double r = radii[sample];
    int worker = threadIdx.x;
    int lane = worker & 31;
    double pb = 0, pa = 0;
    int nb = 0, na = 0;
    if (r > 0) {
        for (int i = blockIdx.y*8+(worker>>5); i < n-1; i += gridDim.y*8) {
            double a=x[3*i], b=x[3*i+1], c=x[3*i+2];
            for (int j=i+1+lane; j<n; j+=32) {
                double p=a-x[3*j], q=b-x[3*j+1], u=c-x[3*j+2];
                double d=fmax(fabs(p),fabs(q));
                nb += (d<=r);
                na += (fmax(d,fabs(u))<=r);
                if (fuzzy) {
                    double v=(p+q+u)*(1.0/3.0);
                    double db=(p-q)*(0.5/r);
                    double da=fmax(fabs(p-v), fmax(fabs(q-v), fabs(u-v)))/r;
                    pb += exp(-db*db);
                    pa += exp(-da*da);
                }
            }
        }
    }
    for (int offset=16; offset>0; offset>>=1) {
        nb += __shfl_down_sync(0xffffffff,nb,offset);
        na += __shfl_down_sync(0xffffffff,na,offset);
        pb += __shfl_down_sync(0xffffffff,pb,offset);
        pa += __shfl_down_sync(0xffffffff,pa,offset);
    }
    if (!lane) {
        double *out = result + 4*sample;
        if (nb) atomicAdd(out,(double)nb);
        if (na) atomicAdd(out+1,(double)na);
        if (pb) atomicAdd(out+2,pb);
        if (pa) atomicAdd(out+3,pa);
    }
}
