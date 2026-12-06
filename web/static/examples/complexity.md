$\Rightarrow T(n)$ is $\Omega (n^{4})$

Therefore, $T(n)$ is $\theta (n^{4})$

(4) $T(n) = \log(3 \times 2^n)$

$$
T(n) = \log(3) + \log(2^n) = \log(3) + \log ( 2 ) \cdot n
$$

thus, $f(n) = n$.

for Big-$O$ : $T(n) \leq c \cdot f(n)$

$$
\Rightarrow \log ( 3 ) + \log ( 2 ) n \leq c \cdot f ( n )
$$

break down:

$\log ( 2 ) n \leq c \cdot n$, let $C_1 = \log ( 2 )$, $n_1 = 1$

$\log(3) \leq c \cdot n$, let $C_2 = \log(3)$, $n_2 = 1$

$C = C_1 + C_2 = \log(6)$, $n_0 = \max\{n_1, n_2\} = 1$

$\Rightarrow T(n)$ is $O(n)$.

for Big-$\Omega$ : $T(n) \geq c \cdot f(n)$

$$
\Rightarrow \log(3) + \log ( 2 ) n \geq c \cdot n
$$

clearly: when $C = 1$, $n \geq 1$

$\log(3) + \log ( 2 ) n \geq 1 \cdot n$, $\Rightarrow C = 1$, $n_0 = 1$

$\Rightarrow T(n)$ is $\Omega(n)$

Therefore, $T(n)$ is $\Theta(n)$
