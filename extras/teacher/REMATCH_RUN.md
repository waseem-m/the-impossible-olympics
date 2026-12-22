# Replication run notes

The [eight-seed design](REMATCH.md) was committed before training. The first launcher stopped as the first learner returned. A receipt carries coefficients as a tuple in memory and as a list in JSON. The receipt checker expected the JSON representation while handling an in-memory record. Normalizing the sequence in the checker corrected this. Training code, seeds, eligibility, endpoints and settings remained unchanged.

One completed run and two started directories are preserved in the first local attempt. Only Early + PPO at 86426 had written a complete record. We restarted all fits in a new directory. Every non-timing field in that first completed receipt matches the repeat, including the log and actor hashes. Charge one repeated 32,768-decision fit plus between zero and two partial fits (at most 65,536 additional decisions) as failed-launch overhead, outside the paired comparison. No extra evaluation or selection resulted.
