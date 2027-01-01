# Deployment

The application is prepared for [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud),
which is free and needs no credit card. It has not been deployed from this repository yet.

## Deploying

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with the GitHub account that owns the repository.
2. Choose **Create app** and select this repository, branch `main`, main file `app.py`.
3. In **Advanced settings**, choose Python 3.12. Python 3.13 and 3.14 also work. The version
   cannot be changed later without deleting and redeploying the app.
4. Deploy. No secrets, environment variables, database or external API are needed.

The platform installs `requirements.txt`. The other requirements files are for development
only and are ignored.

## Readiness report

Measured on a 4-core Linux machine with the packages in `requirements.txt`. The free tier may
provide much less CPU, so expect slower times there.

| Check | Result |
|---|---|
| Installation | Clean on Python 3.12, 3.13 and 3.14; about 410 MB on disk |
| Model file | 260 KB |
| Dataset | 128 KB |
| Memory, server idle | 77 MB |
| Memory, after the first visit | 260 MB |
| Memory, 12 open sessions | 279 MB |
| Server start | about 2 s |
| First visit | about 4 s |
| Later visits | about 1 s |
| Loading the model | about 3 ms |
| One forecast | under 1 ms, CPU only |

Streamlit [documents](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)
limits of 690 MB to 2.7 GB of memory, 0.078 to 2 CPU cores and up to 50 GB of storage, and says
they can change without notice. The app stays below the lowest memory figure. Loading TensorFlow
and making one forecast used 632 MB before Streamlit was even started, which is why the
application runs the network with NumPy.

## Behaviour on the free tier

- **Sleep:** apps without traffic for 12 hours go to sleep. Any visitor can wake them, and that
  visit takes longer. This project does not try to prevent it.
- **Restarts:** everything the app needs is in the repository. It writes no files and runs no
  background process, so a restart loses nothing.
- **Concurrent users:** sessions share one read-only model and keep no shared mutable state.
- **Damaged or missing files:** the affected view shows a short message, details go to the server
  log, and the app recovers once the file is restored.

## Risks

- Free hosting can change or end at any time; continuous availability is not guaranteed.
- At the lowest CPU allocation, starting and waking can take considerably longer than measured here.
- Only direct dependencies are pinned. A rebuild can pick up newer indirect dependencies.
