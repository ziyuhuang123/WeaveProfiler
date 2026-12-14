// An entry whose body opens with a conditional directive left standing alone.
// It holds no probe itself, so `local` never looks at it: only the scope side
// sees this function. Lines are found by tag.
void work(int);

__device__ void stray_leaf(int n) {
    work(n);                            // stray_work
}

__global__ void stray_kernel(int n) {
#endif
    stray_leaf(n);                      // stray_call
}
