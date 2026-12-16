"""Benchmark-calibrated device energy model (Section 3.6 of the manuscript).

No value below was measured by the authors. Every number is traced to a published source:

[F] Ficco et al., Information Fusion 104 (2024) 102189, doi:10.1016/j.inffus.2023.102189.
    Tables 18 and 30 report, for on-board training of two neural networks, the time per epoch and the
    current drawn by ESP32, Raspberry Pi 3 B+ and a PC. Network sizes: Table 9 (classification,
    23.152 kB of float32 weights, 8,000 training samples per node) and Table 11 (regression,
    1.746 kB, 2,280 samples). The supply voltage is not reported; we assume 5 V (USB supply) as
    nominal and 3.3 V as the low end of the range.
[M] Michelinakis et al., IEEE IoT J 8(2) (2021) 1224-1242, doi:10.1109/JIOT.2020.3013949.
    Numbers taken from the accepted manuscript (arXiv:2004.07127), Sec. IX: best-case module
    (BC95, operator 2) with release assistance, 512-byte payload: 0.20 J (good coverage) and
    3.09 J (bad coverage); 20-byte payload: 0.121 J (Table VIII).
[W] Balasubramanian et al., ACM IMC 2009, Table 1: Wi-Fi transfer energy R(x) = 0.007 x + 5.9 J
    (x in kB; the constant is scan/association). HTC Fuze: 0.92 J for a 50 kB transfer (Sec. 3.7).
[C] Casals et al., Sensors 17(10) (2017) 2364, doi:10.3390/s17102364, Tables 5 and 6: state
    currents and durations at 3.6 V, maximum payload and airtime per data rate; EU868 1% duty cycle.

Assumptions (stated in the manuscript and covered by the sensitivity analysis):
  A1  Training FLOPs per sample of an MLP in [F] ~= 6 x number of weights (1 MAC per weight in the
      forward pass, 2 FLOP per MAC, backward ~= 2 x forward). The same rule (with GRU MAC counts)
      is used for our models, so the conversion factor cancels to first order.
  A2  Energy per FLOP measured on [F]'s implementations may overstate optimised firmware; the lower
      end of each compute range is divided by 10 to cover optimised kernels. This factor is an
      assumption, not a measurement.
  A3  Devices are powered for their metering/gateway function anyway, so only incremental
      training and radio energy is charged; idle power is not counted.
  A4  Receiving a message costs the same as sending one of the same size (NB-IoT, Wi-Fi).
  A5  Downlink models are sent at 32 bits; uplink updates at the method's bit width.
"""
import math

# --------------------------------------------------------------------------- [F]
_F_TASKS = {  # weights, samples/epoch, {device: (seconds per epoch, amps)}
    "classification": (23152 / 4, 8000, {"esp32": (321.0, 0.06), "rpi3": (8.0, 0.75), "pc": (2.1, None)}),
    "regression": (1746 / 4, 2280, {"esp32": (7.5, 0.06), "rpi3": (0.3, 0.70), "pc": (0.0036, None)}),
}
_F_PC_WATTS = {"classification": 42.0, "regression": 40.0}
_DEVICE_OF_TIER = {1: "esp32", 2: "rpi3", 3: "pc"}


def joules_per_flop(device, task, volts=5.0):
    w, n, d = _F_TASKS[task]
    sec, amps = d[device]
    power = _F_PC_WATTS[task] if device == "pc" else volts * amps
    return sec * power / (6.0 * w * n)


def compute_param_table():
    tab = {}
    for tier, dev in _DEVICE_OF_TIER.items():
        vals5 = [joules_per_flop(dev, t, 5.0) for t in _F_TASKS]
        vals33 = [joules_per_flop(dev, t, 3.3) for t in _F_TASKS] if dev != "pc" else vals5
        nominal = math.exp(sum(math.log(v) for v in vals5) / len(vals5))
        lo = min(vals33) / 10.0          # A2
        hi = max(vals5)
        tab[tier] = (nominal, lo, hi)
    return tab


_EF = compute_param_table()

# ------------------------------------------------------------------------ radios
NBIOT_MSG_BYTES = 512
LORA_DR5 = dict(payload=242, toa_s=0.3996)   # [C] Table 6, DR5/SF7, max payload airtime
# [C] Table 5 at 3.6 V: (mA, ms) per state for one uplink cycle at DR5; the wait before the second
# receive window is not legible in our copy, so 1000 ms is assumed (RECEIVE_DELAY2 - RECEIVE_DELAY1).
_LORA_STATES = [(22.1, 168.2), (13.3, 83.8), (83.0, 399.6), (27.0, 983.3), (38.1, 12.29),
                (27.1, 1000.0), (35.0, 1.28), (13.2, 147.4), (21.0, 268.0), (13.3, 38.6)]
LORA_J_PER_FRAME = 3.6 * sum(ma * ms for ma, ms in _LORA_STATES) / 1e6
LORA_DUTY = 0.01

NOMINAL = {
    "e_flop": {t: v[0] for t, v in _EF.items()},
    "nbiot_J_per_msg": 0.20,              # [M]
    "wifi_J_per_kB": 0.007,               # [W]
    "wifi_J_fixed": 0.0,                  # gateway stays associated (A3); range up to 5.9 J [W]
    "radio_of_tier": {1: "nbiot", 2: "wifi", 3: "wifi"},
    "radio_J_per_byte": {"nbiot": 0.20 / NBIOT_MSG_BYTES},
}
RANGES = {
    "e_flop_1": (_EF[1][1], _EF[1][2]),
    "e_flop_2": (_EF[2][1], _EF[2][2]),
    "e_flop_3": (_EF[3][1], _EF[3][2]),
    "nbiot_J_per_msg": (0.121, 3.09),     # [M] 20-byte good coverage .. 512-byte bad coverage
    "wifi_J_per_kB": (0.0007, 0.0184),    # A2-style /10 lower bound .. HTC 0.92 J / 50 kB [W]
    "wifi_J_fixed": (0.0, 5.9),           # [W]
}


def radio_energy(nbytes, radio, P):
    if radio == "nbiot":
        return math.ceil(nbytes / NBIOT_MSG_BYTES) * P["nbiot_J_per_msg"]
    if radio == "wifi":
        return nbytes / 1000.0 * P["wifi_J_per_kB"] + P["wifi_J_fixed"]
    if radio == "lora":
        return math.ceil(nbytes / LORA_DR5["payload"]) * LORA_J_PER_FRAME
    raise ValueError(radio)


def round_bytes(n_params, bits_up, bits_down=32):
    return n_params * bits_up / 8.0, n_params * bits_down / 8.0


def round_energy(train_flops, n_params, bits_up, tier, P, radio=None):
    """Energy (J) one client spends in one round (Eq. 2 without the idle term, A3)."""
    radio = radio or P["radio_of_tier"][tier]
    up, down = round_bytes(n_params, bits_up)
    return train_flops * P["e_flop"][tier] + radio_energy(up, radio, P) + radio_energy(down, radio, P)


def lora_upload_hours(nbytes):
    frames = math.ceil(nbytes / LORA_DR5["payload"])
    return frames * LORA_DR5["toa_s"] / LORA_DUTY / 3600.0, frames


if __name__ == "__main__":
    for t, (n, lo, hi) in _EF.items():
        print(f"tier {t}: e_flop nominal {n:.3e} J/FLOP, range {lo:.3e}..{hi:.3e}")
    print(f"LoRaWAN energy per DR5 frame: {LORA_J_PER_FRAME*1000:.0f} mJ")
