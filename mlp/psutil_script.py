import time
import psutil
import threading

def estimate_power_usage_during(func, *args, duration_sec=None, voltage=5.1, **kwargs):
    """
    Estimates energy used during the execution of a function.
    - Parameters:
        - func: The function to run (e.g., inference function).
        - args: Positional arguments for the function.
        - duration_sec: Optional duration in seconds to run the function.
        - voltage: Voltage in volts (default is 5.1V, typical for Raspberry Pi).
    - Returns:
        - A dictionary with average CPU usage, estimated power in watts, and energy used in joules.
    """
    cpu_percentages = []
    start_time = time.time()

    def monitor():
        while not stop_flag[0]:
            cpu_percentages.append(psutil.cpu_percent(interval=1))

    stop_flag = [False]
    monitor_thread = threading.Thread(target=monitor)
    monitor_thread.start()

    func(*args, **kwargs)  # Run your inference here

    stop_flag[0] = True
    monitor_thread.join()

    end_time = time.time()
    duration = duration_sec if duration_sec else end_time - start_time
    avg_cpu = sum(cpu_percentages) / len(cpu_percentages) if cpu_percentages else 0

    est_current = 0.4 + (avg_cpu / 100.0) * 1.5
    power_watts = est_current * voltage
    energy_joules = power_watts * duration

    print(f"\n--- Power Usage Report ---")
    print(f"Average CPU usage: {avg_cpu:.2f}%")
    print(f"Estimated power: {power_watts:.2f} W")
    print(f"Estimated energy used: {energy_joules:.2f} J\n")

    return {
        "avg_cpu": avg_cpu,
        "power_watts": power_watts,
        "energy_joules": energy_joules,
        "duration_sec": duration
    }