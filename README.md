# $l$-Diversity Algorithms

Python (re)implementation of several **$l$-diversity algorithms** for privacy-preserving data publishing.

## Implemented Algorithms

The following algorithms have been implemented and tested:

- **Repair Mechanism** — Constructs $k$-anonymous equivalence classes using [$k$-member clustering](#ref-1) and enforces $l$-diversity through record swapping and EC merging while minimizing information loss. Current version only support for [$K$-member algorithm](#ref-1). This repair mechanism will be expanded to support Incognito, Flash, Lightening, Datafly, Mondrian, and OKA algorithm.
- **[ImSLD](#ref-2)** — Sorts records by their quasi-identifiers and sequentially merges equivalence classes until satisfy both $k$-anonymity and $l$-diversity. Local recoding is applied to each EC.
- **[Systematic](#ref-3)** — A two-phase clustering-based anonymization approach that constructs $k$-anonymous clusters before enforcing $l$-diversity. The clusters violating the diversity constraint are dissolved, and their records are reassigned to satisfied clusters (satisfy both $k$-anonymity and $l$-diversity) by considering information loss and sensitive attribute diversity.
- **[UnitAnony](#ref-4)** — Groups records with identical quasi-identifier values into units and explores generalization schemes through a lattice-based search. ECs satisfying both $k$-anonymity and $l$-diversity are retained and locally generalized, while unresolved units are processed under subsequent generalization schemes. Records that remain non-compliant after the lattice search are suppressed.

## Supported Privacy Models

- Distinct $l$-diversity
- Entropy $l$-diversity
- Recursive ($c$, $l$)-diversity

## Supported Evaluation Metrics

- Normalized Certainty Penalty ($NCP$)
- Discernability Metric ($DM$)
- Normalized Average Equivalence Class Size ($C_{AVG}$)
- Machine Learning Utility

## References

<a id="ref-1"></a>
**[1]** J.-W. Byun, A. Kamra, E. Bertino, and N. Li, “Efficient k-Anonymization Using Clustering Techniques,” in *Database Systems for Advanced Applications (DASFAA 2007)*, Lecture Notes in Computer Science, vol. 4443. Springer, 2007.

<a id="ref-2"></a>
**[2]** B. B. Mehta and U. P. Rao, “Improved l-diversity: Scalable anonymization approach for privacy preserving big data publishing,” *Journal of King Saud University – Computer and Information Sciences*, vol. 34, no. 4, pp. 1423–1430, 2022.

<a id="ref-3"></a>
**[3]** M. E. Kabir, H. Wang, E. Bertino, and Y. Chi, “Systematic clustering method for l-diversity model,” in *Proceedings of the Twenty-First Australasian Conference on Database Technologies (ADC '10)*, vol. 104, pp. 93–102. Australian Computer Society, Inc., 2010.

<a id="ref-4"></a>
**[4]** S. Yuan, J. Yu, T. Yang, and C. Chen, “Unitanony: a fine-grained and practical anonymization framework for better data utility,” *Cybersecurity*, vol. 8, no. 1, p. 43, 2025.
