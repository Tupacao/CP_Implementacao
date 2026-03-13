#include <stdio.h>
#include <stdlib.h>

// Motivos para o compilador NÃO vetorizar:
// - trip count conhecido apenas em tempo de execução
// - acesso indireto (b[(i + 1) % n]) → dependência de memória
// - uso de malloc/free → ponteiros podem se sobrepor (aliasing)
// - tipo escalar float sem vetorização válida detectada
// - chamadas de função (scanf, malloc, free) → efeitos colaterais

// Saída do compilador:
// - devec.c:19:23: missed: couldn't vectorize loop
// - devec.c:9:5:  missed: statement clobbers memory: scanf ("%d", &n);
// - devec.c:11:25: missed: statement clobbers memory: a_36 = malloc (_3);
// - devec.c:12:25: missed: statement clobbers memory: b_38 = malloc (_3);
// - devec.c:25:5:  missed: statement clobbers memory: free (a_36);
// - devec.c:26:5:  missed: statement clobbers memory: free (b_38);

int main() {
    int n;
    scanf("%d", &n);

    float *a = (float*) malloc(n * sizeof(float));
    float *b = (float*) malloc(n * sizeof(float));

    for (int i = 0; i < n; i++) {
        a[i] = i * 0.5f;
        b[i] = n - i;
    }

    for (int i = 0; i < n; i++) {
        a[i] = a[i] + b[(i + 1) % n];
    }

    printf("%f\n", a[n/2]);

    free(a);
    free(b);
    return 0;
}