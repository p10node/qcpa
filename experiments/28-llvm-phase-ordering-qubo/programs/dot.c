// dot product with a redundant multiply and an invariant load
double dot(const double *a, const double *b, int n, const double *scale) {
    double s = 0.0;
    for (int i = 0; i < n; i++) { double t = a[i] * b[i] * (*scale); double u = a[i] * b[i] * (*scale); s += t + u; }
    return s;
}
