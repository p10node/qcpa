// naive matrix multiply, invariant address arithmetic in the inner loop
void matmul(const float *A, const float *B, float *C, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            float acc = 0.0f;
            for (int k = 0; k < n; k++) acc += A[i * n + k] * B[k * n + j] + 0.0f * A[i * n + k];
            C[i * n + j] = acc * 2.0f / 2.0f;
        }
}
