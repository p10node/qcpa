// 1D 3-point stencil, two sweeps with shared invariant coefficients
void stencil(const double *in, double *out, int n, const double *c) {
    for (int sweep = 0; sweep < 2; sweep++)
        for (int i = 1; i + 1 < n; i++) {
            double w0 = c[0] * 1.0, w1 = c[1], w2 = c[0] * 1.0;
            out[i] = w0 * in[i - 1] + w1 * in[i] + w2 * in[i + 1] + (c[1] - c[1]);
        }
}
