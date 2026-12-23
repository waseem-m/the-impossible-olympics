[Report home](README.md) · [Methods](methods.md) · [Athletes](athletes.md) · [Study index](index.md) · [Roadmap](roadmap.md)

# B4 · Research sources

The project’s existing literature inventory. Inclusion indicates background reading, not implementation. Source year follows the inventory, including preprints. See [the evidence review](https://github.com/waseem-m/the-impossible-olympics/blob/e457c87c577d5c03bb50250a811eb1dededa167c/extras/teacher/LITERATURE.md) for how the investigators used them.

## How the new experiments use these ideas

* [PPO](https://arxiv.org/abs/1707.06347) supplies the common policy-gradient baseline. Observations, actions, rewards, value estimation, Gaussian exploration and partial observability connect to the course. The [project source boundary](../../METHODOLOGY.md) includes both Haifa semesters and ACML. Research extensions below are attributed separately. Simulation, graphics and storage are engineering choices.
* [Rapid Motor Adaptation](https://arxiv.org/abs/2107.04034) motivates looking back at the runner's movements. Our [Blind Medley](experiments.md#the-blind-medley) combines four hypotheses from a single frozen controller. Its student is trained on actions from an informed version of itself using [policy distillation](https://arxiv.org/abs/1511.06295). Queries at visited states connect to [interactive imitation](https://proceedings.mlr.press/v15/ross11a.html). We have no growing aggregation buffer in this experiment.
* The [PPD](https://spigler.net/giacomo/files/spigler_tmlr25.pdf) arm uses a particular ratio-weighted penalty in PPO. Its nearest alternatives here are a fixed forward KL and copying alone. [Methods](methods.md) explains their different gradients. The [audit](common.md) measures performance under this implementation, without asserting a general ranking of the source papers.

## Literature inventory

| First author | Year | Source | Work |
|---|---|---|---|
| John Schulman | 2017 | arXiv | [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) |
| Andrei A. Rusu | 2015 | arXiv | [Policy Distillation](https://arxiv.org/abs/1511.06295) |
| Wojciech M. Czarnecki | 2019 | PMLR | [Distilling Policy Distillation](https://proceedings.mlr.press/v89/czarnecki19a.html) |
| Stephane Ross | 2011 | PMLR | [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://proceedings.mlr.press/v15/ross11a.html) |
| Ashwin Balakrishna | 2020 | PMLR | [On-Policy Robot Imitation Learning from a Converging Supervisor](https://proceedings.mlr.press/v100/balakrishna20a.html) |
| Yujin Kim | 2025 | arXiv | [Distilling Realizable Students from Unrealizable Teachers](https://arxiv.org/abs/2505.09546) |
| Christos Kaplanis | 2019 | PMLR | [Policy Consolidation for Continual Reinforcement Learning](https://proceedings.mlr.press/v97/kaplanis19a.html) |
| David Rolnick | 2019 | NeurIPS | [Experience Replay for Continual Learning](https://proceedings.neurips.cc/paper_files/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html) |
| René Traoré | 2019 | arXiv | [DisCoRL: Continual Reinforcement Learning via Policy Distillation](https://arxiv.org/abs/1907.05855) |
| Houlin Li | 2026 | arXiv | [CIDER: Continual Interactive Distillation for Embodied Reinforcement Learning](https://arxiv.org/abs/2608.21899) |
| Lanpei Li | 2024 | arXiv | [Continual Policy Distillation of Reinforcement Learning-based Controllers for Soft Robotic In-Hand Manipulation](https://arxiv.org/abs/2404.04219) |
| Qijun He | 2026 | arXiv | [Continual Policy Consolidation for Lifelong Robot Learning](https://arxiv.org/abs/2601.22475) |
| Ulas Berk Karli | 2026 | arXiv | [RECALL: Recovery Experience Collection for Active Lifelong Learning in Vision-Language-Action Models](https://arxiv.org/abs/2606.23617) |
| Minqi Jiang | 2020 | arXiv | [Prioritized Level Replay](https://arxiv.org/abs/2010.03934) |
| Judith Echevarrieta | 2026 | arXiv | [Best Policy Tracking in Reinforcement Learning](https://arxiv.org/abs/2610.34501) |
| Rishabh Agarwal | 2022 | arXiv | [Reincarnating Reinforcement Learning: Reusing Prior Computation to Accelerate Progress](https://arxiv.org/abs/2206.01626) |
| Zhang-Wei Hong | 2020 | arXiv | [Periodic Intra-Ensemble Knowledge Distillation for Reinforcement Learning](https://arxiv.org/abs/2002.00149) |
| Shirong Liu | 2024 | arXiv | [SelfBC: Self Behavior Cloning for Offline Reinforcement Learning](https://arxiv.org/abs/2408.02165) |
| Tristan Maidment | 2026 | arXiv | [EMAgnet: Parameter-Space EMA Regularization for Policy Gradient Self-Play in Large Games](https://arxiv.org/abs/2606.23995) |
| Junhyuk Oh | 2018 | PMLR | [Self-Imitation Learning](https://proceedings.mlr.press/v80/oh18b.html) |
| Tianhong Dai | 2020 | arXiv | [Episodic Self-Imitation Learning with Hindsight](https://arxiv.org/abs/2011.13467) |
| Marcin Andrychowicz | 2017 | arXiv | [Hindsight Experience Replay](https://arxiv.org/abs/1707.01495) |
| Xue Bin Peng | 2019 | arXiv | [Advantage-Weighted Regression: Simple and Scalable Off-Policy Reinforcement Learning](https://arxiv.org/abs/1910.00177) |
| Ashvin Nair | 2020 | arXiv | [AWAC: Accelerating Online Reinforcement Learning with Offline Datasets](https://arxiv.org/abs/2006.09359) |
| Adrien Ecoffet | 2020 | arXiv | [First return, then explore](https://arxiv.org/abs/2004.12919) |
| Jiaxin Tu | 2025 | arXiv | [Continuous Control of Diverse Skills in Quadruped Robots Without Complete Expert Datasets](https://arxiv.org/abs/2503.03476) |
| Ziwen Zhuang | 2023 | arXiv | [Robot Parkour Learning](https://arxiv.org/abs/2309.05665) |
| Xuxin Cheng | 2023 | arXiv | [Extreme Parkour with Legged Robots](https://arxiv.org/abs/2309.14341) |
| Ziwen Zhuang | 2024 | arXiv | [Humanoid Parkour Learning](https://arxiv.org/abs/2406.10759) |
| Elliot Chane-Sane | 2024 | arXiv | [SoloParkour: Constrained Reinforcement Learning for Visual Locomotion from Privileged Experience](https://arxiv.org/abs/2409.13678) |
| Nikita Rudin | 2025 | arXiv | [Parkour in the Wild: Learning a General and Extensible Agile Locomotion Policy Using Multi-expert Distillation and RL Fine-tuning](https://arxiv.org/abs/2505.11164) |
| Ashish Kumar | 2021 | arXiv | [RMA: Rapid Motor Adaptation for Legged Robots](https://arxiv.org/abs/2107.04034) |
| Fangcheng Jin | 2025 | arXiv | [Teacher Motion Priors: Enhancing Robot Locomotion over Challenging Terrain](https://arxiv.org/abs/2504.10390) |
| Codrin Crismariu | 2026 | arXiv | [MARCH: Model-Assisted Reinforcement Learning for the Perceptive Control of Humanoids over Sparse Footholds](https://arxiv.org/abs/2606.10288) |
| Zhen Wu | 2026 | arXiv | [Perceptive Humanoid Parkour: Chaining Dynamic Human Skills via Motion Matching](https://arxiv.org/abs/2602.15827) |
| Xue Bin Peng | 2018 | arXiv | [DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills](https://arxiv.org/abs/1804.02717) |
| Xue Bin Peng | 2022 | arXiv | [ASE: Large-Scale Reusable Adversarial Skill Embeddings for Physically Simulated Characters](https://arxiv.org/abs/2205.01906) |
| Mike Zhang | 2026 | arXiv | [HuMBLE: Human Motion-Driven Behavior Learning for Embodied Locomotion](https://arxiv.org/abs/2610.10489) |
| Simon Schmitt | 2018 | arXiv | [Kickstarting Deep Reinforcement Learning](https://arxiv.org/abs/1803.03835) |
| Giacomo Spigler | 2025 | TMLR | [Proximal Policy Distillation](https://spigler.net/giacomo/files/spigler_tmlr25.pdf) |
| Zhonghao Yan | 2026 | arXiv | [Leaping Beyond the Teacher via Reinforced On-Policy Distillation for Robotic Manipulation](https://arxiv.org/abs/2612.26675) |
| Kejing Wang | 2026 | arXiv | [ROAD-VLA: Robust Online Adaptation via Self-Distillation for Vision-Language-Action Models](https://arxiv.org/abs/2606.25800) |
| Thomas Anthony | 2017 | arXiv | [Thinking Fast and Slow with Deep Learning and Tree Search](https://arxiv.org/abs/1705.08439) |
| Jost Tobias Springenberg | 2020 | arXiv | [Local Search for Policy Iteration in Continuous Control](https://arxiv.org/abs/2010.05545) |
| Kwangjun Ahn | 2023 | PMLR | [Model Predictive Control via On-Policy Imitation Learning](https://proceedings.mlr.press/v211/ahn23a.html) |
| Jiayi Luo | 2026 | arXiv | [Rollback: Experience Backtracking in World Models for Policy Improvement](https://arxiv.org/abs/2610.36068) |
| Jonas Hübotter | 2026 | PMLR | [Reinforcement Learning via Self-Distillation](https://proceedings.mlr.press/v306/hubotter26a.html) |
| Idan Shenfeld | 2026 | arXiv | [Self-Distillation Enables Continual Learning](https://arxiv.org/abs/2601.19897) |
| Abbas Abdolmaleki | 2018 | arXiv | [Maximum a Posteriori Policy Optimisation](https://arxiv.org/abs/1806.06920) |
| Tommaso Furlanello | 2018 | arXiv | [Born Again Neural Networks](https://arxiv.org/abs/1805.04770) |
| Maximilian Igl | 2020 | arXiv | [Transient Non-Stationarity and Generalisation in Deep Reinforcement Learning](https://arxiv.org/abs/2006.05826) |
| Karl W Cobbe | 2021 | PMLR | [Phasic Policy Gradient](https://proceedings.mlr.press/v139/cobbe21a.html) |
| Yang Li | 2026 | arXiv | [RISE: Recursive Improvement via Self-Extrapolating Policy Distillation](https://arxiv.org/abs/2609.05295) |
| Shaolong Li | 2026 | arXiv | [One-Step Flow Policy: Self-Distillation for Fast Visuomotor Policies](https://arxiv.org/abs/2603.12480) |
| Shafeef Omar | 2026 | arXiv | [DiPLO: Self-distilled Diffusion Planning for Loco-manipulation](https://arxiv.org/abs/2610.24847) |
| Junlin Long | 2026 | arXiv | [WAM-Policy: World Action Models with On-Policy Distillation for Quadrupedal Loco-Manipulation](https://arxiv.org/abs/2611.24011) |
| Glen Berseth | 2018 | arXiv | [Progressive Reinforcement Learning with Distillation for Multi-Skilled Motion Control](https://arxiv.org/abs/1802.04765) |
| Yee Whye Teh | 2017 | arXiv | [Distral: Robust Multitask Reinforcement Learning](https://arxiv.org/abs/1707.04175) |
| Lemon Foxmere | 2026 | arXiv | [Teaching a Robot Dog New Tricks: Diverse Quadruped Skills via Combined Reinforcement and Imitation Learning with Adversarial Task Selection](https://arxiv.org/abs/2610.10601) |
| Mikel Malagón | 2025 | arXiv | [Self-Composing Policies for Scalable Continual Reinforcement Learning](https://arxiv.org/abs/2506.14811) |
| Tiantian Zhang | 2022 | arXiv | [Dynamics-Adaptive Continual Reinforcement Learning via Progressive Contextualization](https://arxiv.org/abs/2209.00347) |
| Lerrel Pinto | 2017 | PMLR | [Robust Adversarial Reinforcement Learning](https://proceedings.mlr.press/v70/pinto17a.html) |
| Eugene Vinitsky | 2020 | arXiv | [Robust Reinforcement Learning using Adversarial Populations](https://arxiv.org/abs/2008.01825) |
| Minqi Jiang | 2021 | arXiv | [Replay-Guided Adversarial Environment Design](https://arxiv.org/abs/2110.02439) |
| Martin Mráz | 2026 | arXiv | [Dynamic Context Scheduling: Learning Beyond the Static Universe](https://arxiv.org/abs/2608.20799) |

## How the two-sport comparisons use the sources

The project uses the [course evidence and boundary](../../METHODOLOGY.md) and the [earlier algorithm audit](../../finals/COURSE.md). The motor actor uses a Gaussian policy, the discrete selector a categorical policy, and both learn with PPO. Matching the marginal law counts is an experimental control. A one-decision course designer is an application of contextual bandits. We use ordinary policy distillation as an explicitly identified research extension. Our teacher is a saved policy from the same career. The calibration, multiple-comparison procedure, simulation rewinds and independent judges contribute to evidence quality. None supplies an extra reward to a final exam entrant.

[Generalized advantage estimation](https://arxiv.org/abs/1506.02438) trades variance for bias in the policy update. [Dynamics randomization](https://arxiv.org/abs/1710.06537) trains across physical settings. [Dynamic Context Scheduling](https://arxiv.org/html/2608.20799v1) studies when to vary the training context and tests on static contexts. We ask what happens if the test itself changes mid-stride. [Robust Adversarial RL](https://proceedings.mlr.press/v70/pinto17a.html) uses a competing policy to disturb the protagonist. Our selector can choose only a legal time or course. Freezing it before the second phase lets us test what the athlete learned on ordinary races without the opponent.
