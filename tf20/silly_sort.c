/*
Tempos de execução (gcc -O3 -fopenmp):

// Para n = 50000 elementos
//  Versão sequencial:          0m5.170s
//  Versão paralela (multicore): 0m2.762s
//  Versão paralela (GPU):       0m0.634s
*/

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main()
{
    int i, j, n = 50000;

    // Alocação dos vetores
    int *in = (int *)calloc(n, sizeof(int));
    int *pos = (int *)calloc(n, sizeof(int));
    int *out = (int *)calloc(n, sizeof(int));

    // Inicializa vetor de entrada em ordem reversa
    #pragma omp parallel for
    for (i = 0; i < n; i++)
        in[i] = n - i;

    // === CÓDIGO EXECUTADO NA GPU ===
    // Copiamos os dados para GPU e trazemos de volta os resultados
    #pragma omp target map(to: in[0:n]) map(tofrom: pos[0:n])
    #pragma omp teams distribute parallel for simd private(j)
    for (i = 0; i < n; i++)
    {
        for (j = 0; j < n; j++)
        {
            if (in[i] > in[j])
                pos[i]++;
        }
    }

    // Move elementos para posição final
    #pragma omp target map(to: in[0:n], pos[0:n]) map(from: out[0:n])
    #pragma omp teams distribute parallel for simd
    for (i = 0; i < n; i++)
        out[pos[i]] = in[i];

    // Verifica se o resultado está correto
    int failed = 0;
    #pragma omp parallel for reduction(+:failed)
    for (i = 0; i < n; i++)
    {
        if (i + 1 != out[i])
            failed++;
    }

    if (failed)
        printf("test failed (%d erros)\n", failed);
    else
        printf("test passed\n");

    free(in);
    free(pos);
    free(out);

    return 0;
}
