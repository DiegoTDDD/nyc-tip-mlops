# Spec 002: Keep the live app awake

## Problem
Streamlit Community Cloud now puts an app to sleep after 12 hours without a visit. The health
check ran once a day, so for about half of each day a visitor (a recruiter opening the link) met
the "This app has gone to sleep" screen instead of the dashboard. Seen on 2026-11-30: every
Streamlit app of the portfolio was asleep.

## Requirements
- R1 The scheduled health check runs every 4 hours, so the app is visited well within 12 hours
  even when GitHub delays a scheduled run.
- R2 The README says so.

## Acceptance
- The next scheduled runs pass and the app opens without the sleep screen.
