/*
    Foi usada uma entrada de 1_000_000_000 para que tivesse uma diferença visível de tempo.

        Sequencial -> 0m13.785s
        Paralelo exercício Anterior -> 0m8.439s
        Paralelo com Escalonamento -> 0m7.466s
*/

/*
 * Adapted from: http://w...content-available-to-author-only...s.org/sieve-of-eratosthenes
 */
#include <stdio.h>
#include <omp.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

int sieveOfEratosthenes(int n)
{
    // Create a boolean array "prime[0..n]" and initialize
    // all entries it as true. A value in prime[i] will
    // finally be false if i is Not a prime, else true.
    int primes = 0;
    bool *prime = (bool *)malloc((n + 1) * sizeof(bool));
    int sqrt_n = sqrt(n);

    memset(prime, true, (n + 1) * sizeof(bool));

    #pragma omp parallel for schedule(static,chunk)
    for (int p = 2; p <= sqrt_n; p++)
    {
        // If prime[p] is not changed, then it is a prime
        if (prime[p] == true)
        {
            // Update all multiples of p
            for (int i = p * 2; i <= n; i += p)
                prime[i] = false;
        }
    }

    // count prime numbers
    #pragma omp parallel for reduction(+:primes)
    for (int p = 2; p <= n; p++)
        if (prime[p])
            primes++;

    return (primes);
}

int main()
{
    int n = 100000000;
    printf("%d\n", sieveOfEratosthenes(n));
    return 0;
}