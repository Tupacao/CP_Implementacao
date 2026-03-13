/*
Versão sequencial:
    real    0m38.542s
    user    0m38.504s
    sys     0m0.012s

Versão paralela (multicore):
    real    0m10.313s
    user    0m40.882s
    sys     0m0.019s

Versão paralela (GPU):
    real    0m2.991s
    user    0m1.144s
    sys     0m1.832s
    warps_launched = 3125
    warp_execution_efficiency = 86.2 %
*/

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

void mm(double *a, double *b, double *c, int width)
{

    // VERSÃO PARALELA
    // Descomente o pragma abaixo para rodar no CPU multicore
    // #pragma omp parallel for collapse(2)
    for (int i = 0; i < width; i++)
    {
        for (int j = 0; j < width; j++)
        {
            double sum = 0.0;
            for (int k = 0; k < width; k++)
            {
                double x = a[i * width + k];
                double y = b[k * width + j];
                sum += x * y;
            }
            c[i * width + j] = sum;
        }
    }

    // VERSÃO GPU
    // Descomente o bloco a seguir para executar na GPU
    /*
    #pragma omp target map(to: a[0:width*width], b[0:width*width]) map(from: c[0:width*width])
    #pragma omp teams distribute parallel for simd collapse(2)
    for (int i = 0; i < width; i++)
    {
        for (int j = 0; j < width; j++)
        {
            double sum = 0.0;
            for (int k = 0; k < width; k++)
            {
                double x = a[i * width + k];
                double y = b[k * width + j];
                sum += x * y;
            }
            c[i * width + j] = sum;
        }
    }
    */
}

int main()
{
    int width = 2000;

    double *a = (double *)malloc(width * width * sizeof(double));
    double *b = (double *)malloc(width * width * sizeof(double));
    double *c = (double *)malloc(width * width * sizeof(double));

    for (int i = 0; i < width; i++)
    {
        for (int j = 0; j < width; j++)
        {
            a[i * width + j] = i;
            b[i * width + j] = j;
            c[i * width + j] = 0.0;
        }
    }

    double start = omp_get_wtime();
    mm(a, b, c, width);
    double end = omp_get_wtime();

    printf("Tempo total: %.3f s\n", end - start);
    printf("C[0][0] = %.2f | C[%d][%d] = %.2f\n",
           c[0], width - 1, width - 1, c[(width - 1) * width + (width - 1)]);

    free(a);
    free(b);
    free(c);

    return 0;
}
