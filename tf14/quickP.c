/*

- sequencial (2 cores ): 2.0109402s
- paralelo (2 threads, OpenMP):  2.757593s
- Speedup (seq/par):                   0.7292
*/

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

static inline void swap(int *a, int *b)
{
    int t = *a;
    *a = *b;
    *b = t;
}

static int partition(int arr[], int low, int high)
{
    int pivot = arr[high];
    int i = low - 1;
    for (int j = low; j <= high - 1; j++)
    {
        if (arr[j] <= pivot)
        {
            i++;
            swap(&arr[i], &arr[j]);
        }
    }
    swap(&arr[i + 1], &arr[high]);
    return i + 1;
}

static void quickSort_seq(int arr[], int low, int high)
{
    if (low < high)
    {
        int pi = partition(arr, low, high);
        quickSort_seq(arr, low, pi - 1);
        quickSort_seq(arr, pi + 1, high);
    }
}

static void quickSort_parallel_sections(int arr[], int low, int high)
{
    if (low < high)
    {
        int pi = partition(arr, low, high);

        #pragma omp parallel num_threads(2)
        {
            #pragma omp sections
            {
                #pragma omp section
                quickSort_seq(arr, low, pi - 1);

                #pragma omp section
                quickSort_seq(arr, pi + 1, high);
            }
        }
    }
}

static void printArray(const int arr[], int size)
{
    for (int i = 0; i < size; i++)
        printf("%d ", arr[i]);
    printf("\n");
}

int main(void)
{
    int n = 10000000;
    int *arr = (int *)malloc((size_t)n * sizeof(int));

    for (int i = 0; i < n; i++)
        arr[i] = rand() % n;

    quickSort_parallel_sections(arr, 0, n - 1);

    quickSort_seq(arr, 0, n - 1);

    free(arr);
    return 0;
}
