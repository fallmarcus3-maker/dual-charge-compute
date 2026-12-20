"""retention.py: how far the 15,000-year holding figure can be trusted.

limits.py takes one measured point (Li 2025: the worse end state lost 10% in 24 hours at 400 C), assumes
the loss is a single thermally activated process with a 1.1 eV barrier, and scales it to 85 C. This script
asks what happens to that figure if the assumption is wrong, in the three ways a device physicist would raise:

  A  a second, low-barrier leak hides under the measured loss at 400 C and takes over when the cell is cool
  B  the measured loss is not thermally activated at 1.1 eV at all (the same paper reports 12% at 600 C)
  C  the stored level is held by phase separation, which a 16 nm pillar may not support

Run:  .venv/bin/python retention.py     (writes retention_results.json)
Every figure is arithmetic on published points; nothing here is a measurement, and nothing has been measured
at 85 C or at 16 nm by anyone.
"""
import json, math, os
import architecture as A

KB_EV = 8.617e-5
YEAR = 3.156e7
T_HOT, T_OP = A.T_WRITE + 273.15, A.T_OP + 273.15
HALF_LEVEL = 0.5 / (A.LEVELS - 1)                     # share of the range that is half a level
TAU_HOT = 86400 / -math.log(0.9)                      # [paper] Li 2025: 10% lost in 24 h at 400 C, read as an exponential decay
TEN_YEARS = 10 * YEAR


def slower(ea, t_k=T_OP, t_ref=T_HOT):
    """How many times slower a process with barrier ea (eV) runs at t_k than at t_ref."""
    return math.exp(ea / KB_EV * (1 / t_k - 1 / t_ref))


def single(ea):
    return TAU_HOT * slower(ea) * HALF_LEVEL / YEAR      # years to lose half a level at 85 C


def two_paths(share, ea_low, ea_high=1.1):
    """A: at 400 C a share of the measured loss rate comes from a second path with a lower barrier."""
    rate = (1 - share) / (TAU_HOT * slower(ea_high)) + share / (TAU_HOT * slower(ea_low))
    return HALF_LEVEL / rate / YEAR


def main():
    out = dict(anchor="Li 2025: 10% of the worse end state in 24 h at 400 C; analog states shown for 12 h at 400 C only",
               half_level_pct_of_range=HALF_LEVEL * 100, times_slower_at_85c_by_barrier_ev={}, years_single_barrier={})
    print("Single barrier (what the paper assumes): years to lose half a level at 85 C")
    for ea in (0.38, 0.6, 0.8, 1.0, 1.1, 1.2):
        out["times_slower_at_85c_by_barrier_ev"][ea] = slower(ea); out["years_single_barrier"][ea] = single(ea)
        print(f"   {ea:4.2f} eV: {slower(ea):9.3g} x slower than at 400 C -> {single(ea):12,.2f} years")
    need = math.log(TEN_YEARS / (TAU_HOT * HALF_LEVEL)) * KB_EV / (1 / T_OP - 1 / T_HOT)
    out["barrier_needed_for_10_years_ev"] = need
    print(f"   barrier needed for 10 years: {need:.2f} eV")

    print("\nA. A second leak with a lower barrier, hidden under the measured loss at 400 C")
    out["A_two_paths_years"] = {}
    for ea_low in (0.38, 0.6, 0.8):
        row = {s: two_paths(s, ea_low) for s in (1e-6, 1e-4, 1e-2, 0.1)}
        # the largest hidden share that still leaves 10 years
        lo, hi = 1e-12, 1.0
        for _ in range(80):
            mid = math.sqrt(lo * hi)
            lo, hi = (mid, hi) if two_paths(mid, ea_low) > 10 else (lo, mid)
        out["A_two_paths_years"][ea_low] = dict(by_share_at_400c=row, largest_share_for_10_years=lo)
        print(f"   low path {ea_low:.2f} eV: " + ", ".join(f"{s:g} of the 400 C loss -> {y:,.1f} y" for s, y in row.items()) + f";  10 years needs its share below {lo:.1e}")
    print("   (0.38 eV was fitted to the drift of a tantalum-oxide resistive memory of another kind between 30 and 150 C, Lin 2017;")
    print("    0.4-1.1 eV is reported for mixed oxygen-ion and proton conduction in porous zirconia films above 120 C, Scherrer 2013, abstract only)")

    print("\nB. Is the measured loss thermally activated at all?")
    r600 = slower(1.1, 600 + 273.15, T_HOT)               # < 1: faster at 600 C
    loss_600_predicted = 1 - 0.9 ** (1 / r600)
    ea_implied = math.log(math.log(0.88) / math.log(0.9)) * KB_EV / (1 / T_HOT - 1 / (600 + 273.15))
    out["B"] = dict(times_faster_at_600c_if_1p1_ev=1 / r600, loss_in_24h_at_600c_predicted_pct=loss_600_predicted * 100, loss_in_24h_at_600c_reported_pct=12.0,
                    barrier_implied_by_400c_and_600c_points_ev=ea_implied, years_at_that_barrier=single(ea_implied))
    print(f"   a 1.1 eV process runs {1 / r600:.0f} x faster at 600 C than at 400 C: the 10% lost in 24 h at 400 C would be {loss_600_predicted * 100:.0f}% at 600 C")
    print(f"   the same paper reports 12% at 600 C. Read as one activated process, the two points give {ea_implied:.2f} eV, and {single(ea_implied) * 365:.1f} days at 85 C.")
    print("   So the measured loss is not the 1.1 eV process. Taken literally (a loss that barely depends on temperature) it would be fatal at 85 C,")
    print("   but other cells contradict that reading: under 1% lost in two months (Gross 2025, abstract only), states steady for 24 h at 200 C (Kim 2023).")
    print("   Kim 2023 project 15 to 35 years at 85 C for their tungsten-oxide cell, as a lower bound, by scaling with the 1.1-1.2 eV of its gate current:")
    print("   the same kind of extrapolation as ours, made by people who built the cell, and equally untested at 85 C.")
    print("   More likely it is a one-off settling after the write, or oxygen exchanged with the gas around the device.")
    print("   Either way its rate cannot be scaled to 85 C with any barrier, in either direction.")

    print("\nC. If the level is held by phase separation (the authors' own explanation)")
    width = 4.0                                            # [assumed] nm, width of the boundary between oxygen-rich and oxygen-poor phases. Not known for tantalum oxide: 4 nm is the value Burch 2009 use for lithium iron phosphate
    d = A.PILLAR_D / A.nm
    area_ratio = (500e-6 * 1750e-6) / (math.pi * (A.PILLAR_D / 2) ** 2)
    out["C"] = dict(pillar_nm=d, interface_width_nm=width, pillar_in_interface_widths=d / width, separation_survives_above_widths=2.5, widest_boundary_that_still_separates_nm=d / 2.5,
                    measured_channel_area_over_pillar_area=area_ratio, smallest_device_with_retention_data_for_this_oxide_um=20,
                    analog_levels_shown="about 10 for 12 h at 400 C (Li 2025); 5 for 10 h at 200 C (Kim 2023, tungsten oxide); "
                                        "four devices of 20 to 60 um, one level each, for 22 h at 190 C (Lee 2026, a two-terminal memory in the same oxide)")
    print(f"   The pillar is {d:.0f} nm across: {d / width:.0f} boundary widths, if the boundary is {width:.0f} nm wide as in the battery material the theory was written for.")
    print(f"   That theory (Burch 2009) has the tendency to separate shrink as a particle nears the boundary width, and survive above about 2.5 widths.")
    print(f"   So the pillar separates if the boundary in tantalum oxide is narrower than {d / 2.5:.1f} nm. That width has not been measured.")
    print(f"   The measured channel had {area_ratio:.1e} times the area of this pillar. The smallest devices with retention data for this oxide are 20 um across (Lee 2026).")
    print("   Inside the gap there is no driving force, so holding does not depend on a barrier at all: better than 15,000 years, in principle.")
    print("   Outside it the cell is a solid solution and relaxes like the titanium-oxide cell quoted by Kim 2023: about a day at 25 C, 100 s at 70 C.")
    solid = dict(hold_s_25c=86400, hold_s_70c=100)
    ea_solid = math.log(solid["hold_s_25c"] / solid["hold_s_70c"]) * KB_EV / (1 / 298.15 - 1 / 343.15)
    hold_85 = solid["hold_s_70c"] / math.exp(ea_solid / KB_EV * (1 / 343.15 - 1 / T_OP))
    out["C"].update(solid_solution_barrier_ev=ea_solid, solid_solution_hold_s_at_85c=hold_85)
    print(f"   That cell's two points give {ea_solid:.2f} eV and about {hold_85:.0f} s at 85 C: useless as weight storage.")
    share = out["A_two_paths_years"][0.38]["largest_share_for_10_years"]
    out["verdict"] = ("The 15,000 years illustrates one assumption; it is not a prediction. The published mechanism does not license it, "
                      "the measured point it starts from does not behave as a 1.1 eV process, and at 16 nm the outcome ranges from seconds (if the phases stop separating) to effectively forever (if they still do). "
                      f"What the arithmetic does support: ten years at 85 C needs a barrier of {need:.2f} eV or more, and survives a hidden 0.38 eV leak "
                      f"only if that leak is under {share * 100:.0f}% of the loss seen at 400 C. Ten years at 85 C is plausible and undemonstrated.")
    print("\n" + out["verdict"])
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "retention_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
