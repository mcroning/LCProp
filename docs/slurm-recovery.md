# Reconnecting to a Slurm job

The runner writes `slurm.json` inside the local run folder before sending
the submission. Once Slurm replies, the file records the job ID and
submission time. Keep this folder together with its request package.

An empty accounting reply leaves the last known state unchanged. An
explicit requeue can return a running job to the queue. Each accounting
poll has a 30-second deadline. Five consecutive missing replies or
transport errors interrupt monitoring. The job may still be running.

Restore network access and use the same configured Python Slurm runner
and artifact root. Pass the IDs from the receipt as strings.

```python
result = runner.resume_monitoring(run_id, job_id)
```

This verifies the saved request and endpoint before polling. It never
submits a new job or requests automatic cleanup. Use one monitor at a
time. A verified receipt or an existing output directory blocks repeat
retrieval. Preserve any partially downloaded directory for manual
inspection. The desktop does not reconnect automatically.

If the receipt says `submission_uncertain`, the scheduler reply was
not recorded. Check Slurm accounting and the unique run directory with
the cluster operator before considering another submission. A job
number alone cannot establish which request ran.
