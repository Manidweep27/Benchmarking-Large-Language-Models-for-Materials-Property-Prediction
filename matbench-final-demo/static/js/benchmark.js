
document.addEventListener("DOMContentLoaded", function () {

    // 1. Dynamic chart bar widths
    document.querySelectorAll(".bar-fill").forEach(function (bar) {
        const width = Number(bar.dataset.width);

        if (Number.isFinite(width)) {
            bar.style.width =
                Math.max(0, Math.min(100, width)) + "%";
        }
    });

    // 2. Model table search
    const tables = document.querySelectorAll(".scroll table");

    tables.forEach(function (table) {

        const searchBox = document.createElement("input");

        searchBox.type = "text";
        searchBox.placeholder = "Search models...";
        searchBox.className = "benchmark-search";

        table.parentElement.insertBefore(searchBox, table);

        searchBox.addEventListener("input", function () {

            const search = searchBox.value.toLowerCase();

            table.querySelectorAll("tbody tr").forEach(function (row) {

                row.style.display =
                    row.textContent.toLowerCase().includes(search)
                        ? ""
                        : "none";

            });
        });
    });

    // 3. Highlight table rows on click
    document.querySelectorAll(".scroll tbody tr").forEach(function (row) {

        row.addEventListener("click", function () {

            row.classList.toggle("selected-row");

        });

    });

    // 4. Export benchmark table to CSV
    const tablesForExport = document.querySelectorAll(".scroll table");

    tablesForExport.forEach(function (table, index) {

        const button = document.createElement("button");

        button.textContent = "Download CSV";
        button.className = "benchmark-export";

        table.parentElement.insertBefore(button, table);

        button.addEventListener("click", function () {

            const rows = [...table.querySelectorAll("tr")];

            const csv = rows.map(function (row) {

                return [...row.querySelectorAll("th, td")]
                    .map(cell =>
                        '"' + cell.innerText.replace(/"/g, '""') + '"'
                    )
                    .join(",");

            }).join("\n");

            const blob = new Blob(
                ["\uFEFF" + csv],
                { type: "text/csv;charset=utf-8;" }
            );

            const url = URL.createObjectURL(blob);
            const link = document.createElement("a");

            link.href = url;
            link.download = "benchmark_results_" + (index + 1) + ".csv";
            link.click();

            URL.revokeObjectURL(url);

        });

    });

});
