Here are all 50 problems, each as its own `.txt` file, ready to feed directly into the pipeline with one command. Here is the full list organized by domain:

---

## The 50 Problems — By Domain

### Millennium Prize Problems (7 unsolved, highest stakes)
These are the most famous unsolved problems in mathematics. A correct solution carries a $1 million prize from the Clay Mathematics Institute. No current AI model can solve any of them.

| # | File | Problem |
| :- | :--- | :--- |
| 1 | `riemann_hypothesis.txt` | All non-trivial zeros of the Riemann zeta function have real part 1/2 |
| 2 | `p_vs_np.txt` | Does P = NP? |
| 3 | `navier_stokes_existence.txt` | Existence and smoothness of 3D Navier-Stokes solutions |
| 4 | `birch_swinnerton_dyer.txt` | BSD Conjecture for elliptic curves over Q |
| 5 | `hodge_conjecture.txt` | Every Hodge class is a rational combination of algebraic cycles |
| 6 | `yang_mills_mass_gap.txt` | Yang-Mills existence and mass gap |

### Famous Long-Standing Conjectures (Number Theory)
| # | File | Problem |
| :- | :--- | :--- |
| 7 | `collatz_conjecture.txt` | Collatz sequence always reaches 1 |
| 8 | `twin_prime_conjecture.txt` | Infinitely many twin primes |
| 9 | `goldbach_conjecture.txt` | Every even integer > 2 is a sum of two primes |
| 10 | `erdos_straus_conjecture.txt` | 4/n = 1/x + 1/y + 1/z for all n ≥ 2 |
| 11 | `carmichael_totient.txt` | Carmichael's totient function conjecture |
| 12 | `lehmer_totient.txt` | Lehmer's totient problem |
| 13 | `mahler_3_2_problem.txt` | Mahler's 3/2 problem |
| 14 | `newman_conjecture.txt` | Partition function congruences |
| 15 | `scholz_conjecture.txt` | Addition chain length bound |
| 16 | `singmaster_conjecture.txt` | Pascal's triangle entry multiplicities |

### Perfect and Special Numbers (Number Theory)
| # | File | Problem |
| :- | :--- | :--- |
| 17 | `perfect_numbers.txt` | Are there infinitely many perfect numbers? |
| 18 | `odd_perfect_numbers.txt` | Do any odd perfect numbers exist? |
| 19 | `quasiperfect_numbers.txt` | Do any quasiperfect numbers exist? |
| 20 | `almost_perfect_non_power_2.txt` | Non-power-of-2 almost perfect numbers |
| 21 | `idoneal_numbers.txt` | Are there 65, 66, or 67 idoneal numbers? |
| 22 | `amicable_opposite_parity.txt` | Amicable pairs of opposite parity |
| 23 | `betrothed_same_parity.txt` | Betrothed pairs of same parity |
| 24 | `coprime_amicable.txt` | Relatively prime amicable pairs |
| 25 | `inf_amicable.txt` | Infinitely many amicable pairs |
| 26 | `inf_betrothed.txt` | Infinitely many betrothed numbers |
| 27 | `inf_giuga.txt` | Infinitely many Giuga numbers |
| 28 | `lychrel_base_10.txt` | Lychrel numbers in base 10 |
| 29 | `odd_noncototients.txt` | Odd noncototients |
| 30 | `odd_weird.txt` | Odd weird numbers |
| 31 | `2_5_perfect.txt` | (2,5)-perfect numbers |
| 32 | `taxicab_5_2_n.txt` | Taxicab(5,2,n) for n > 1 |
| 33 | `covering_system_odd_distinct.txt` | Covering system with odd distinct moduli |
| 34 | `pi_normal.txt` | Is π a normal number? |
| 35 | `irrational_algebraic_normal.txt` | Are all irrational algebraic numbers normal? |
| 36 | `10_solitary.txt` | Is 10 a solitary number? |

### FrontierMath Open Problems (Combinatorics, Algebra, Geometry)
| # | File | Problem |
| :- | :--- | :--- |
| 37 | `hadamard_668.txt` | Find a Hadamard matrix of order 668 |
| 38 | `ramsey_book_graphs.txt` | Tight lower bound on Ramsey numbers for book graphs |
| 39 | `hypergraph_ramsey.txt` | Construct large hypergraphs without a specific property |
| 40 | `diophantine_finiteness.txt` | Finiteness problem for Diophantine equations |
| 41 | `arithmetic_kakeya.txt` | Arithmetic Kakeya Conjecture upper bounds |
| 42 | `degree_sensitivity.txt` | Degree vs sensitivity for Boolean functions |
| 43 | `singularities_surface.txt` | KLT del Pezzo surface with > 7 singular points in char 3 |
| 44 | `steiner_systems.txt` | Large Steiner systems construction |
| 45 | `2_adic_galois.txt` | Absolute Galois group of 2-adic numbers |
| 46 | `inverse_galois_m23.txt` | Polynomial with Galois group M₂₃ |

### Graph Theory and Combinatorics
| # | File | Problem |
| :- | :--- | :--- |
| 47 | `erdos_faber_lovasz.txt` | Erdős-Faber-Lovász conjecture |
| 48 | `hadwiger_conjecture.txt` | Hadwiger's conjecture (k-chromatic → Kₖ minor) |
| 49 | `frankl_conjecture.txt` | Frankl's union-closed sets conjecture |
| 50 | `chromatic_number_plane.txt` | Chromatic number of the plane (Hadwiger-Nelson) |

---

## How to Run All 50 Through the Pipeline

```bash
for f in problems/*.txt; do
    name=$(basename $f .txt)
    python3 m3i_orchestrator.py \
        --problem $f \
        --output results/${name}.json
done
```

That single loop runs all 50 problems overnight and generates your full training dataset automatically. None of these problems have known solutions that Claude or Gemini could have memorized — they are all genuinely open. Your PhD collaborator can also add their own active research problems to the `problems/` folder and they will be picked up by the same loop.
