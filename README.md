# The Impossible Olympics

**Can a runner learn to handle a surprise by practising when the physics changes?** Three simulated athletes compete on Earth, in low gravity, on ice and with a weakened motor group. The stadium runs on actions produced by learned policies in MuJoCo.

| Athlete | What changes during practice? |
| --- | --- |
| Blitz | Every race uses Earth conditions. |
| Atlas | The physics can change between races. |
| Jolt | The physics can also change during a race. |

The crucial comparison is Atlas versus Jolt. At every training decision the two groups receive the same number of samples in each physical condition. What differs is when each body experiences a change. We also replay the same physical states with different controllers to separate the immediate response from the state the athlete brought to the disturbance.

The specialist extension asks a second question. **If you put a 40 cm hurdle in front of an athlete and tell it the bar is only 12 cm high, what happens?** We test two bodies against solid collidable hurdles. The extra events also include swimming and a biped on a changing track.

## Project status

The five-event study is complete. The separate specialist experiments are being evaluated. This private source edition is being assembled from the verified local project. It will include code, selected checkpoints, reports and interactive recordings. The large film and training archives stay outside Git.

The project uses course methods including policy gradients, REINFORCE, baselines, actor–critic updates, Gaussian policies, PPO, generalized advantage estimation and explicit exploration comparisons. The specialist experiments use Gaussian PPO. Simulation, scoring and graphics are separate from the learning methods.

University of Haifa · Reinforcement learning · Team-neutral edition. Developed with substantial ChatGPT and Codex assistance. Third-party software, assets and fonts retain their respective licenses.

