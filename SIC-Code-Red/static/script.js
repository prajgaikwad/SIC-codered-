document.addEventListener("DOMContentLoaded", function () {

    const semesterRaw = document.getElementById("semester-data");
    if (!semesterRaw) return;

    const semesterData = JSON.parse(semesterRaw.textContent);
    if (!semesterData || semesterData.length === 0) return;

    // Use the human‑readable semester name coming from the backend
    const labels = semesterData.map(s => s.name);
    const attendanceData = semesterData.map(s => parseFloat(s.attendance));
    const cgpaData = semesterData.map(s => parseFloat(s.cgpa));

    const canvas = document.getElementById("lineChart");
    if (!canvas) return;

    const ctx = canvas.getContext("2d");

    
    const attendanceGradient = ctx.createLinearGradient(0, 0, 0, 400);
    attendanceGradient.addColorStop(0, "rgba(59,130,246,0.6)");
    attendanceGradient.addColorStop(1, "rgba(59,130,246,0.05)");

    const cgpaGradient = ctx.createLinearGradient(0, 0, 0, 400);
    cgpaGradient.addColorStop(0, "rgba(16,185,129,0.6)");
    cgpaGradient.addColorStop(1, "rgba(16,185,129,0.05)");

    new Chart(ctx, {
        type: "line",
        data: {
            labels: labels,
            datasets: [
                {
                    label: "Attendance %",
                    data: attendanceData,
                    borderColor: "#3b82f6",
                    backgroundColor: attendanceGradient,
                    fill: true,
                    borderWidth: 3,
                    tension: 0.45,
                    yAxisID: "y1",
                    pointRadius: 5,
                    pointHoverRadius: 8
                },
                {
                    label: "CGPA",
                    data: cgpaData,
                    borderColor: "#10b981",
                    backgroundColor: cgpaGradient,
                    fill: true,
                    borderWidth: 3,
                    tension: 0.45,
                    yAxisID: "y2",
                    pointRadius: 5,
                    pointHoverRadius: 8
                }
            ]
        },
        options: {
            responsive: true,
            interaction: {
                mode: "index",
                intersect: false
            },
            plugins: {
                legend: {
                    labels: {
                        color: "#ffffff",
                        font: {
                            size: 14,
                            weight: "bold"
                        }
                    }
                },
                tooltip: {
                    backgroundColor: "#0f172a",
                    titleColor: "#ffffff",
                    bodyColor: "#e2e8f0",
                    borderColor: "#334155",
                    borderWidth: 1,
                    padding: 12,
                    cornerRadius: 10
                }
            },
            scales: {
                x: {
                    ticks: { color: "#cbd5e1" },
                    grid: { color: "rgba(255,255,255,0.05)" }
                },
                y1: {
                    position: "left",
                    min: 0,
                    max: 100,
                    ticks: { color: "#3b82f6" },
                    grid: { color: "rgba(255,255,255,0.05)" }
                },
                y2: {
                    position: "right",
                    min: 0,
                    max: 10,
                    ticks: { color: "#10b981" },
                    grid: { drawOnChartArea: false }
                }
            },
            animation: {
                duration: 2000,
                easing: "easeInOutQuart"
            }
        }
    });

    // ✨ Animated Counter Effect
    document.querySelectorAll(".stat-value").forEach(el => {

        const finalValue = parseFloat(el.textContent);
        if (isNaN(finalValue)) return;

        let start = 0;
        const duration = 1500;
        const stepTime = 20;
        const increment = finalValue / (duration / stepTime);

        const counter = setInterval(() => {
            start += increment;
            if (start >= finalValue) {
                el.textContent = finalValue;
                clearInterval(counter);
            } else {
                el.textContent = start.toFixed(1);
            }
        }, stepTime);

    });

});