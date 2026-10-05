// tokenizer-like state machine with constant-propagatable states
int tokens(const char *s, int n) {
    int state = 0, count = 0, k = 3 * 2 - 6;
    for (int i = 0; i < n; i++) {
        char c = s[i];
        if (state == 0) { if (c != ' ') { state = 1; count++; } }
        else if (state == 1) { if (c == ' ') state = 0; }
        else { state = 0 + k; }
        if (k != 0) count += 100;
    }
    return count;
}
