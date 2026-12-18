# Reconstructing Monaco 2024: a strategy retrospective

> Every number in this note is a placeholder filled from `docs/writeups/data/monaco_2024.json`,
> which `scripts/monaco_2024_study.py` computes from the warehouse, the degradation model and the
> simulator benchmark. Edit `2024_monaco_strategy.template.md`, not the rendered `.md`.
>
> **Corrections to the earlier draft.** The earlier version quoted figures that no committed code
> produced. Three were also wrong on the data: the Monaco pit loss (21.8 s, now measured below), a
> "drive from the back" by Pérez (the data has {{int:perez_laps_recorded}} laps for him: he retired in
> the lap-1 crash), and a lap-51 stop for Russell (he made no stop; Hamilton and Verstappen were the
> Mercedes and Red Bull drivers who stopped around lap 51). Claims that the data cannot check were
> removed.

## The race

Charles Leclerc won the 2024 Monaco Grand Prix from pole. A lap-1 red flag let every team change
tyres without a pit stop. The warehouse has no timing for lap 1; the first recorded lap is lap
{{int:tyres/first_recorded_lap}}, with {{int:tyres/n_drivers_with_laps}} drivers still running.

## Decision 1: which tyre for the restart

After the red flag, {{int:tyres/n_on_hard}} drivers ran the hard and {{int:tyres/n_on_medium}} the
medium. {{int:tyres/n_no_further_stop}} of the {{int:tyres/n_drivers_with_laps}} never stopped again.

**What a stop would cost.** Median green-flag pit loss at Monaco: {{numci:pit_loss/all_monaco:1}} s,
from {{int:pit_loss/all_monaco/n}} stops across the Monaco races in the warehouse.

**What fresh tyres would give back.** The degradation model expects a hard tyre to lose
{{num:hard_wear/model_delta_age10_to_70_s:1}} s per lap between tyre age 10 and 70 at Monaco. On that
curve, a stop on lap 40 for fresh hards would gain about {{num:fresh_hard_gain_if_stop_lap40_s:0}} s
over the rest of the race, more than the pit loss.

**What actually happened on track.** For the {{int:hard_wear/measured_n_drivers}} hard-tyre drivers
with enough clean laps, the median lap time changed by {{num:hard_wear/measured_median_delta_s:1}} s
from early in the stint (tyre age 5-15) to late (age 65-75); a negative value means the late laps
were faster. The model's wear did not show up in lap times, which fits a field managing its pace
rather than running at the tyre's limit (an interpretation; the data does not record intent). And at
Monaco a faster car rarely passes, so time gained on fresh tyres does not turn into positions.
{{int:n_same_place}} of the {{int:n_classified}} classified finishers ended in the place they held on
lap {{int:tyres/first_recorded_lap}}.

## Who stopped under green

{{text:green_stops_md}}

## Decision 3: Russell on mediums

Russell ran the medium from the restart to the flag with {{int:russell/n_pits}} stops. He was
P{{int:russell/start_among_classified}} among the classified finishers after the restart and finished
P{{int:russell/actual_among_classified}}. The simulator, given his strategy, put him at a median of
P{{num:russell/sim_median:0}} (interquartile range P{{num:russell/sim_q25:0}}-P{{num:russell/sim_q75:0}}).

## How well the simulator did on this race

With an overtaking threshold of {{num:simulator/overtake_difficulty_s:1}} s per lap (tuned on the
other Monaco races, never on this one) and a pit loss of {{num:simulator/pit_loss_used_s:1}} s, the
simulator's mean absolute error over the {{int:n_classified}} classified finishers was
{{num:simulator/sim_mae:2}} positions. Keeping the post-lap-1 order scores
{{num:simulator/baseline_mae:2}}; sorting by race pace scores {{num:simulator/pace_rank_mae:2}}.
Monaco is the race where track position matters most, and the post-lap-1 order is already close to
the finish, so the simulator does not beat that baseline here. Its overall gain comes from races
where strategy actually reshuffles the order.

## Takeaways

1. **Monaco pit loss is ordinary; Monaco passing is not.** The measured Monaco pit loss is close to
   the {{num:pit_loss/all_circuits_median_s:1}} s median green-flag pit loss across all circuits. What
   makes a Monaco stop expensive is the places it costs, not the seconds.
2. **A tyre model alone points the wrong way here.** It says a stop pays back; the measured lap
   times and the inability to pass say it does not. Strategy tools for street circuits need the
   track-position term.

## What I'd build next

- An overtaking-difficulty feature in the undercut classifier, using the per-circuit thresholds the
  simulator benchmark already tunes.
- A pace-management flag for the degradation model, so a field that is cruising does not look like
  a tyre that is not wearing.

---

*Built with Pit Wall Intelligence: [github.com/CCallahan308/pit-wall-intelligence](https://github.com/CCallahan308/pit-wall-intelligence).*
