// Para entrada de 50000 elementos
//  normal = 0m5.170s
//  paralelo = 0m2.762s
// Para entrada de 30000 elementos
//  normal = 0m1.911s
//  paralelo = 0m1.087s

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main()
{
    int i, j, n = 50000;

    // Allocate input, output and position arrays
    int *in = (int *)calloc(n, sizeof(int));
    int *pos = (int *)calloc(n, sizeof(int));
    int *out = (int *)calloc(n, sizeof(int));

// Initialize input array in the reverse order
    #pragma omp parallel for num_threads(2)
    for (i = 0; i < n; i++)
        in[i] = n - i;

// Silly sort (you have to make this code parallel)
    #pragma omp parallel for schedule(guided) private(j) num_threads(2)
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            if (in[i] > in[j])
                pos[i]++;

// Move elements to final position
    #pragma omp parallel for num_threads(2)
    for (i = 0; i < n; i++)
        out[pos[i]] = in[i];

// Check if answer is correct
    #pragma omp parallel for num_threads(2)
    for (i = 0; i < n; i++)
        if (i + 1 != out[i])
        {
            printf("test failed\n");
            exit(0);
        }

    printf("test passed\n");
}
