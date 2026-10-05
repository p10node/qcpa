// byte histogram with a switch and duplicate loads
void hist(const unsigned char *s, int n, int *h, int *cls) {
    for (int i = 0; i < n; i++) {
        unsigned char c = s[i];
        h[c]++;
        switch (c) { case 'a': case 'e': case 'i': case 'o': case 'u': cls[0]++; break; case ' ': case '\n': cls[1]++; break; default: cls[2] += (s[i] == c); }
    }
}
