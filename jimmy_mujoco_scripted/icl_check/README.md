# Can the ICL student learn from the scripted controller? (pilot, 5 s)

**Result: not as-is.** A goal-seeing BC MLP (the student's best case; the ICL
transformer must also infer the goal) trained on `LowStall` demos gets
**0% success** on 60 fresh Q1-Q3 goals.

| BC trained on (300 goals x 8 eps, 5 s) | Success | Mean final overlap |
|---|---|---|
| Clean script demos (79% script success) | 0% | 0.12 |
| + last 8 actions as input | 0% | 0.10 |
| DART: noise 0/.1/.2/.3 executed, clean label | 0% | 0.21 |

Sanity: reset states match demos exactly; train action error is low.
`diag.py`: BC reaches and pushes the T but misses the script's decisions
(when to stop, switch faces, back off; one rollout pushed the T 41 cm past
the goal). Those come from the script's internal plan, which the state does
not contain. The ManiSkill PPO teacher is memoryless, which is why ICL on
PPO demos works.

**15 s (team focus):** not tested yet. Use `Robust`, `--horizon 750`
(50 Hz). Expect the same problem or worse (more decisions per episode).
Context: 750 steps at stride 4 = 375 tokens/demo, so k=8 needs stride ~30,
k <= 2, chunked tokens, or a longer position limit.

Next steps, if pursued: ~10x data (v1 used ~20k demos), then rerun the BC
check; launch the ICL run only if BC > ~50%. Or make the script replan from
the current state each step so its actions depend less on hidden state.

## Files
- `collect_mj.py`: demos in ICL format (`obs [G,E,T,43]`, goal in cols 41,42), `--ctl`, `--horizon`, `--noise` (DART)
- `bc_train.py` (torch): goal-seeing BC -> `bc_net.npz`; `bc_roll.py` (MuJoCo venv): closed-loop eval
- `diag.py`: script vs BC rollout traces; `render.py`: mp4 of any episode (front + overhead)

```
python collect_mj.py train.npz --goals 300 --episodes 8 --horizon 250 --ctl LowStall --noise 0 0.1 0.2 0.3
python bc_train.py train.npz --only-success 0 && python bc_roll.py bc_net.npz
```
