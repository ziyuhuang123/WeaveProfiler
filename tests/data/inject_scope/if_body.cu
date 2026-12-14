// An entry whose whole body is one #if whose condition the parser cannot read:
// `and`/`or`/`not`/`bitand` in a condition parse as an ERROR, `&&` does not.
// The shape three real DeepGEMM kernels have. Lines are found by tag.
void setup(int);
void work(int);
void more(int);
void other(int);

__global__ void if_body_kernel(int n) {
#if FOO and not BAR                     // if_cond
    setup(n);                           // if_setup
    work(n);                            // if_work
    more(n);                            // if_more
#else
    other(n);                           // if_other
#endif
}
