// A chain function that holds no probe and whose braces the parser lost track
// of: one closing brace short, at the end of the file so both definitions
// survive. Lines are found by tag.
void work(int);

__device__ void lost_leaf(int n) {
    work(n);                            // lost_work
}

__global__ void lost_kernel(int n) {
    lost_helper(n);                     // lost_call
}

void lost_helper(int n) {
    if (n > 0) {
        lost_leaf(n);                   // lost_mid
}
