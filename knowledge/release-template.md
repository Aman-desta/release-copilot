---
id: release-template
kind: template
title: Release document template
version: 2026-11-10
---

# Release document template

Every release gets a release document for the change advisory board. The title, the facts table and the headings
are fixed; each section below says what its body must contain. Every factual sentence cites its evidence.

## Summary

Two to four sentences: what the release does for users, and whether it looks ready to deploy. A synthesis of the
sections below, which carry the citations.

## Scope

One bullet per ticket in the release, with its type and status. Tickets that are not Done are called out.

## Changes by area

What changed, grouped by area (a component or a folder), citing the pull requests and commits. Commits without a
pull request are listed separately.

## Quality and security

CI checks, the quality gate, test coverage and every open security alert, with its severity and the patched version.

## Deployment and migration notes

Where the release deploys, what production runs now, and every database migration with what a rollback does to it.

## Risks

Every risk, most severe first: blocking alerts, a failing gate or checks, untracked commits and missing evidence.
State what each risk means for the deployment and what must happen before the swap.

## Rollback summary

How to roll back the release notes describe: swap back to the release production runs now, verify health, and any
migration caveat. Link the rollback runbook.
