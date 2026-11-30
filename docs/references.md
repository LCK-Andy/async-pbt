# References and related work

`async-pbt` is an engineering extraction of asynchronous population-based
training infrastructure. It does **not** claim the PBT algorithm as novel. This
page records the algorithmic lineage and the project context; code lineage is
recorded separately in [provenance](provenance.md).

If you use this software in research, cite the software itself
([CITATION.cff](../CITATION.cff)) and the relevant papers below.

## Algorithmic lineage

### PBT — the foundation

Jaderberg et al. introduced population-based training as an asynchronous
exploit/explore procedure: members train independently, periodically copy
weights from better members, and perturb hyperparameters. `async-pbt` follows
that template but uses completed-episode evidence, recipient-owned restart
transactions, and explicit freshness/compatibility checks.

### Generalized PBT — broader population management

Li et al. generalised the PBT framework and studied population-level scheduling,
exploration, and mutation choices. It is background for the design space; this
package is not an implementation of that framework.

### PB2 — a different perturbation strategy

PB2 replaces PBT's random perturbation with a population-based bandit
formulation. `async-pbt` does **not** implement PB2 proposals; the comparison is
included so the boundary is explicit.

### DexPBT — closest published system

DexPBT applies PBT to dexterous hand-arm manipulation at scale. It is the
closest published system in this domain and an important reference; the direct
code lineage, however, is the LEAP Hand project described below. `async-pbt` is
not an exact reproduction and makes no superiority claim.

## Project and integration context

- **LEAP Hand** is the source project for the dexterous-manipulation
  experiments from which this package was extracted.
- **Isaac Lab** is the upstream environment and PBT code lineage; the extracted
  integration retains the relevant BSD notices.
- **RL-Games 1.6.5** is the trainer integration target. It is a dependency, not
  part of the PBT algorithm.

## Citations

1. Jaderberg, M., Dalibard, V., Osindero, S., Czarnecki, W. M., Donahue, J.,
   Razavi, A., Vinyals, O., Green, T., Dunning, I., Simonyan, K., Fernando, C.,
   and Kavukcuoglu, K. (2017). *Population Based Training of Neural Networks.*
   arXiv:1711.09846. <https://arxiv.org/abs/1711.09846>

2. Li, A., Spyra, O., Perel, S., Dalibard, V., Jaderberg, M., Gu, C., Budden,
   D., Harley, T., and Gupta, P. (2019). *A Generalized Framework for
   Population Based Training.* Proceedings of the 25th ACM SIGKDD International
   Conference on Knowledge Discovery & Data Mining, 1791–1799.
   <https://doi.org/10.1145/3292500.3330649>

3. Parker-Holder, J., Nguyen, V., and Roberts, S. (2020). *Provably Efficient
   Online Hyperparameter Optimization with Population-Based Bandits.* Advances
   in Neural Information Processing Systems 33. <https://arxiv.org/abs/2002.02518>

4. Petrenko, A., Allshire, A., State, G., Handa, A., and Makoviychuk, V. (2023).
   *DexPBT: Scaling up Dexterous Manipulation for Hand-Arm Systems with
   Population Based Training.* Robotics: Science and Systems XIX.
   <https://doi.org/10.15607/RSS.2023.XIX.037>

5. Shaw, K., Agarwal, A., and Pathak, D. (2023). *LEAP Hand: Low-Cost,
   Efficient, and Anthropomorphic Hand for Robot Learning.* Robotics: Science
   and Systems XIX. <https://doi.org/10.15607/RSS.2023.XIX.089>

6. Mittal, M., Roth, P., Tigue, J., Richard, A., Zhang, O., Du, P., et al.
   (2025). *Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal
   Robot Learning.* arXiv:2511.04831. <https://arxiv.org/abs/2511.04831>

7. RL-Games contributors. *RL-Games: A High-performance Framework for
   Reinforcement Learning.* Version 1.6.5, MIT License.
   <https://github.com/Denys88/rl_games>

## Further reading

Jaderberg, M., Czarnecki, W. M., Dunning, I., Marris, L., Lever, G., Castañeda,
A. G., et al. (2019). *Human-level performance in 3D multiplayer games with
population-based reinforcement learning.* Science, 364(6443), 859–865.
<https://doi.org/10.1126/science.aau6249>

## BibTeX

```bibtex
@article{jaderberg2017population,
  title   = {Population Based Training of Neural Networks},
  author  = {Jaderberg, Max and Dalibard, Valentin and Osindero, Simon and
             Czarnecki, Wojciech M. and Donahue, Jeff and Razavi, Ali and
             Vinyals, Oriol and Green, Tim and Dunning, Iain and Simonyan, Karen
             and Fernando, Chrisantha and Kavukcuoglu, Koray},
  journal = {arXiv preprint arXiv:1711.09846},
  year    = {2017},
  url     = {https://arxiv.org/abs/1711.09846}
}

@inproceedings{li2019generalized,
  title     = {A Generalized Framework for Population Based Training},
  author    = {Li, Ang and Spyra, Ola and Perel, Sagi and Dalibard, Valentin and
               Jaderberg, Max and Gu, Chenjie and Budden, David and Harley, Tim
               and Gupta, Pramod},
  booktitle = {Proceedings of the 25th ACM SIGKDD International Conference on
               Knowledge Discovery \& Data Mining},
  pages     = {1791--1799},
  year      = {2019},
  doi       = {10.1145/3292500.3330649}
}

@inproceedings{parkerholder2020provably,
  title     = {Provably Efficient Online Hyperparameter Optimization with
               Population-Based Bandits},
  author    = {Parker-Holder, Jack and Nguyen, Vu and Roberts, Stephen},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {33},
  year      = {2020},
  url       = {https://arxiv.org/abs/2002.02518}
}

@inproceedings{petrenko2023dexpbt,
  title     = {DexPBT: Scaling up Dexterous Manipulation for Hand-Arm Systems
               with Population Based Training},
  author    = {Petrenko, Aleksei and Allshire, Arthur and State, Gavriel and
               Handa, Ankur and Makoviychuk, Viktor},
  booktitle = {Robotics: Science and Systems XIX},
  year      = {2023},
  doi       = {10.15607/RSS.2023.XIX.037}
}

@inproceedings{shaw2023leap,
  title     = {LEAP Hand: Low-Cost, Efficient, and Anthropomorphic Hand for
               Robot Learning},
  author    = {Shaw, Kenneth and Agarwal, Ananye and Pathak, Deepak},
  booktitle = {Robotics: Science and Systems XIX},
  year      = {2023},
  doi       = {10.15607/RSS.2023.XIX.089}
}

@article{mittal2025isaaclab,
  title   = {Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal
             Robot Learning},
  author  = {Mittal, Mayank and Roth, Pascal and Tigue, James and Richard,
             Antoine and Zhang, Octi and Du, Peter and others},
  journal = {arXiv preprint arXiv:2511.04831},
  year    = {2025},
  url     = {https://arxiv.org/abs/2511.04831}
}

@misc{rlgames,
  title        = {RL-Games: A High-performance Framework for Reinforcement
                  Learning},
  author       = {{RL-Games contributors}},
  howpublished = {\url{https://github.com/Denys88/rl_games}},
  note         = {Version 1.6.5, MIT License}
}
```
