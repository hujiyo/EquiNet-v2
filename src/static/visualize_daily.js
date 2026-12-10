// 模型赚钱效应看板前端逻辑
// 数据从 <script type="application/json" id="daily-data">…</script>、
// id="daily-meta" 与 id="daily-portfolio" 三个节点注入。
// daily 是「每批选股持有到 T+3 的收益%（含止损）」；portfolio 是逐日盯市的
// 资金模拟净值（初始=1）。两者不是同一个序列，不能互相换算。
(function () {
    function readJSON(id, fallback) {
        const node = document.getElementById(id);
        if (!node) return fallback;
        try {
            const v = JSON.parse(node.textContent);
            return v == null ? fallback : v;
        } catch (e) {
            console.error('[visualize_daily] ' + id + ' 解析失败:', e);
            return fallback;
        }
    }
    const DATA = readJSON('daily-data', []);
    const META = readJSON('daily-meta', {});
    const PORT = readJSON('daily-portfolio', []);

    // ===== 基础序列 =====
    const daily = (DATA || []).slice().sort((a, b) => a.yyyymmdd - b.yyyymmdd);
    const N = daily.length;
    const labels = daily.map(d => d.date);
    const returns = daily.map(d => d.return_pct);     // 每批选股的持有收益 %
    const counts = daily.map(d => d.count);
    // 选股上限：top_n 模式用 TOP_N_PER_DAY，全局阈值模式用 MAX_SELECT_PER_DAY；
    // 任一为 0/未配置（不限数量）时无"选股不足"概念，underSelectIdx 自然为空
    const maxSelect = (META.mode === 'top_n_per_day' && META.top_n_per_day > 0)
        ? META.top_n_per_day
        : (META.max_select_per_day > 0 ? META.max_select_per_day : 0);

    // ===== 10日移动平均（按批）=====
    const ma10 = [];
    for (let i = 0; i < N; i++) {
        const s = Math.max(0, i - 9);
        const slice = returns.slice(s, i + 1);
        ma10.push(+(slice.reduce((a, b) => a + b, 0) / slice.length).toFixed(4));
    }

    // ===== 资金模拟净值曲线与回撤 =====
    const portfolio = (PORT || []).slice().sort((a, b) => a.yyyymmdd - b.yyyymmdd);
    const hasPort = portfolio.length >= 2;   // 单点画不成曲线，少于两点时按"无曲线"处理
    const portLabels = portfolio.map(p => p.date);
    const portValues = portfolio.map(p => p.value);
    const portCum = portValues.map(v => (v - 1) * 100);   // 累计收益率 %
    const drawdowns = [];                                 // 相对峰值的回撤 %（≤0）
    let peakEq = 1;                                       // 初始净值=1，首个交易日前也算峰值
    for (let i = 0; i < portfolio.length; i++) {
        if (portfolio[i].value > peakEq) peakEq = portfolio[i].value;
        const dd = peakEq > 0 ? (portfolio[i].value - peakEq) / peakEq * 100 : 0;
        drawdowns.push(+dd.toFixed(4));
    }

    // 没有曲线时按 meta 说明原因，不猜：null=未启用（含旧产物），0=启用但无成交，
    // >0=有净值但这些日子映射不到交易日（曲线只丢显示点，meta 数字仍完整）。
    const portDays = (typeof META.portfolio_days === 'number') ? META.portfolio_days : null;
    const portEmptyReason = portDays == null
        ? '该文件没有资金模拟结果（旧产物，或该次评估未启用模拟）'
        : (portDays === 0
            ? '资金模拟已运行，但区间内没有成交'
            : '资金模拟产生了 ' + portDays + ' 天净值，但这些日子在行情库里映射不到交易日（多发生在数据尾部）');

    // ===== 统计量（按批）=====
    const winCount = returns.filter(r => r > 0).length;
    const lossCount = returns.filter(r => r < 0).length;
    const flatCount = returns.filter(r => r === 0).length;
    const winRate = N ? winCount / N * 100 : 0;
    const avgReturn = N ? returns.reduce((a, b) => a + b, 0) / N : 0;
    const maxSingleWin = N ? Math.max.apply(null, returns) : 0;
    const maxSingleLoss = N ? Math.min.apply(null, returns) : 0;
    const variance = N ? returns.reduce((s, r) => s + (r - avgReturn) * (r - avgReturn), 0) / N : 0;
    const stdDev = Math.sqrt(variance);
    const sharpeApprox = stdDev > 0 ? (avgReturn / stdDev) * Math.sqrt(N) : 0;
    const avgWin = winCount > 0 ? returns.filter(r => r > 0).reduce((a, b) => a + b, 0) / winCount : 0;
    const avgLoss = lossCount > 0 ? Math.abs(returns.filter(r => r < 0).reduce((a, b) => a + b, 0) / lossCount) : 0;
    const profitLossRatio = avgLoss > 0 ? avgWin / avgLoss : (avgWin > 0 ? Infinity : 0);
    const avgCount = N ? counts.reduce((a, b) => a + b, 0) / N : 0;
    const underSelectIdx = counts.map((c, i) => c < maxSelect ? i : -1).filter(i => i >= 0);

    // 资金模拟的两个汇总数来自 meta；缺失时显式显示 —，不拿逐批收益去凑
    const totalPortPct = (typeof META.portfolio_total_return_pct === 'number')
        ? META.portfolio_total_return_pct : null;
    const maxDdPct = (typeof META.portfolio_max_drawdown_pct === 'number')
        ? META.portfolio_max_drawdown_pct : null;

    // ===== 顶部 meta 行 =====
    document.getElementById('metaLine').textContent =
        '模型: ' + (META.model || '?') + '  |  区间: ' + (META.start_date || '?') + ' ~ ' + (META.end_date || '?') +
        (META.begin_date ? '  |  --begin: ' + META.begin_date : '') +
        '  |  阈值: ' + (META.threshold != null ? (+META.threshold).toFixed(6) : '?');
    document.getElementById('totalDaysFoot').textContent = N;

    // ===== 统计卡片 =====
    const fmtPct = v => (v >= 0 ? '+' : '') + (+v).toFixed(2) + '%';
    const fmtNum = (v, d = 2) => (+v).toFixed(d);
    // 回撤幅度（正数，%）：显示成负号是"相对峰值亏了多少"的惯例
    const fmtDrawdown = v => v == null ? '—' : (v > 0 ? '-' : '') + fmtNum(v, 2) + '%';
    const cls = (cond, negCond) => cond ? 'positive' : (negCond ? 'negative' : 'neutral');
    const cards = [
        { label: '有效交易日', value: String(N), cls: 'neutral', sub: 'count>0 的日子' },
        { label: '资金模拟总收益率', value: totalPortPct == null ? '—' : fmtPct(totalPortPct),
          cls: totalPortPct == null ? 'neutral' : cls(totalPortPct >= 0, true), sub: '逐日买卖模拟（含持仓上限）' },
        { label: '最大回撤', value: fmtDrawdown(maxDdPct),
          cls: (maxDdPct != null && maxDdPct > 0) ? 'negative' : 'neutral', sub: '基于资金模拟净值' },
        { label: '胜率', value: fmtNum(winRate, 1) + '%', cls: cls(winRate >= 50, true), sub: winCount + '赢/' + lossCount + '亏/' + flatCount + '平' },
        { label: '平均每批收益', value: fmtPct(avgReturn), cls: cls(avgReturn >= 0, true), sub: '每批持有到 T+3' },
        { label: '最大单批盈利', value: (maxSingleWin >= 0 ? '+' : '') + fmtNum(maxSingleWin, 1) + '%', cls: 'highlight', sub: '最佳批次' },
        { label: '最大单批亏损', value: fmtNum(maxSingleLoss, 1) + '%', cls: 'negative', sub: '最差批次' },
        { label: '盈亏比', value: isFinite(profitLossRatio) ? fmtNum(profitLossRatio, 2) : '∞', cls: profitLossRatio >= 2 ? 'positive' : 'neutral', sub: 'avgWin/avgLoss' },
        { label: '夏普近似', value: fmtNum(sharpeApprox, 2), cls: sharpeApprox >= 1 ? 'positive' : 'neutral', sub: '按批数折算' },
        { label: '平均选股数', value: fmtNum(avgCount, 1), cls: 'neutral', sub: '每批入选只数' },
    ];
    document.getElementById('statsGrid').innerHTML = cards.map(c =>
        '<div class="stat-card"><div class="label">' + c.label + '</div>' +
        '<div class="value ' + c.cls + '">' + c.value + '</div><div class="sub">' + c.sub + '</div></div>'
    ).join('');

    // 通用 tooltip 标题
    const ttTitle = ctx => ctx[0].label;

    // 没有资金模拟数据时，用文字说明替换掉图，而不是画一条假的累计线
    function replaceChartWithNote(canvasId, text) {
        const canvas = document.getElementById(canvasId);
        const note = document.createElement('div');
        note.className = 'empty-chart';
        note.textContent = text;
        canvas.replaceWith(note);
    }

    // ===== 图表1：每批选股持有收益 =====
    const ctx1 = document.getElementById('chartReturns').getContext('2d');
    const barColors = returns.map(r => r >= 0 ? 'rgba(63,185,80,0.75)' : 'rgba(248,81,73,0.75)');
    const barBorders = returns.map(r => r >= 0 ? 'rgba(63,185,80,0.95)' : 'rgba(248,81,73,0.95)');
    const underSelectScatter = underSelectIdx.map(i => ({ x: i, y: returns[i] }));

    new Chart(ctx1, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: '每批持有收益 %', data: returns,
                    backgroundColor: barColors, borderColor: barBorders,
                    borderWidth: 0.3, borderRadius: 1,
                    barPercentage: 0.85, categoryPercentage: 0.9, order: 1,
                },
                {
                    label: '10批移动平均', data: ma10, type: 'line',
                    borderColor: '#d29922',
                    backgroundColor: 'rgba(210,153,34,0.08)',
                    borderWidth: 1.8, pointRadius: 0, tension: 0.35, fill: false, order: 0,
                },
                {
                    label: '选股不足标记', data: underSelectScatter, type: 'scatter',
                    backgroundColor: '#f0883e',
                    borderColor: '#fff', borderWidth: 1.2,
                    pointRadius: 6, pointStyle: 'triangle', order: -1, showLine: false,
                },
            ],
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            plugins: {
                legend: {
                    labels: {
                        color: '#c9d1d9', usePointStyle: true, padding: 16, font: { size: 11 },
                        filter: item => !(item.datasetIndex === 2 && underSelectScatter.length === 0),
                    },
                },
                tooltip: {
                    backgroundColor: '#1c2129', titleColor: '#e6edf3', bodyColor: '#c9d1d9',
                    borderColor: '#58a6ff', borderWidth: 1, padding: 10,
                    callbacks: {
                        title: ttTitle,
                        label: c => {
                            const i = c.dataIndex;
                            if (c.datasetIndex === 0) return '收益: ' + fmtPct(returns[i]) + ' | 选股: ' + counts[i];
                            if (c.datasetIndex === 1) return 'MA10: ' + fmtPct(ma10[i]);
                            if (c.datasetIndex === 2) return '选股不足: ' + counts[i] + ' 只';
                            return '';
                        },
                    },
                },
            },
            scales: {
                x: { ticks: { color: '#8b949e', maxTicksLimit: 30, autoSkip: true, font: { size: 9 } }, grid: { color: '#30363d33' } },
                y: {
                    title: { display: true, text: '每批收益 (%)', color: '#8b949e' },
                    ticks: { color: '#8b949e', callback: v => (v >= 0 ? '+' : '') + v.toFixed(1) + '%' },
                    grid: { color: '#30363d55' },
                },
            },
        },
    });

    // ===== 图表2：资金模拟净值（逐日盯市）=====
    if (!hasPort) {
        replaceChartWithNote('chartCumulative',
            portEmptyReason + '。逐批收益每批独立，不能连乘成资金曲线，所以这里不画线。');
    } else {
        const ctx2 = document.getElementById('chartCumulative').getContext('2d');
        new Chart(ctx2, {
            type: 'line',
            data: {
                labels: portLabels,
                datasets: [
                    {
                        label: '资金模拟累计收益 %', data: portCum, borderColor: '#3fb950',
                        backgroundColor: 'rgba(63,185,80,0.07)', borderWidth: 2.2,
                        pointRadius: 0, tension: 0.3, fill: true, order: 0,
                    },
                ],
            },
            options: {
                responsive: true, maintainAspectRatio: false,
                interaction: { mode: 'index', intersect: false },
                plugins: {
                    legend: { labels: { color: '#c9d1d9', usePointStyle: true, padding: 16, font: { size: 11 } } },
                    tooltip: {
                        backgroundColor: '#1c2129', titleColor: '#e6edf3', bodyColor: '#c9d1d9',
                        borderColor: '#3fb950', borderWidth: 1, padding: 10,
                        callbacks: {
                            title: ttTitle,
                            label: c => '累计收益: ' + fmtPct(portCum[c.dataIndex]) +
                                ' | 净值: ' + fmtNum(portValues[c.dataIndex], 4),
                        },
                    },
                },
                scales: {
                    x: { ticks: { color: '#8b949e', maxTicksLimit: 30, autoSkip: true, font: { size: 9 } }, grid: { color: '#30363d33' } },
                    y: {
                        title: { display: true, text: '累计收益率 (%)', color: '#8b949e' },
                        ticks: { color: '#8b949e', callback: v => (v >= 0 ? '+' : '') + v.toFixed(1) + '%' },
                        grid: { color: '#30363d55' },
                    },
                },
            },
            plugins: [{
                id: 'zeroLineCum',
                beforeDraw(ch) {
                    const { ctx, scales } = ch;
                    const y0 = scales.y.getPixelForValue(0);
                    ctx.save();
                    ctx.strokeStyle = 'rgba(230,237,243,0.45)';
                    ctx.lineWidth = 1.3;
                    ctx.setLineDash([8, 4]);
                    ctx.beginPath();
                    ctx.moveTo(scales.x.left, y0);
                    ctx.lineTo(scales.x.right, y0);
                    ctx.stroke();
                    ctx.setLineDash([]);
                    ctx.restore();
                },
            }],
        });
    }

    // ===== 图表3：回撤（基于资金模拟净值）=====
    if (!hasPort) {
        replaceChartWithNote('chartDrawdown', portEmptyReason + '，无法计算回撤。');
    } else {
        const ctx3 = document.getElementById('chartDrawdown').getContext('2d');
        new Chart(ctx3, {
            type: 'line',
            data: {
                labels: portLabels,
                datasets: [
                    {
                        label: '回撤 %', data: drawdowns, borderColor: '#f85149',
                        backgroundColor: 'rgba(248,81,73,0.10)', borderWidth: 1.8,
                        pointRadius: 0, tension: 0.25, fill: true,
                    },
                    {
                        // 与统计卡同源：直接用 meta 的模拟结果，不在（尾部可能丢点的）曲线上再算一遍
                        label: '最大回撤线',
                        data: maxDdPct == null ? [] : Array(portLabels.length).fill(-maxDdPct),
                        borderColor: '#f0883e',
                        backgroundColor: 'transparent', borderWidth: 1.2, borderDash: [8, 5],
                        pointRadius: 0, tension: 0, fill: false,
                    },
                ],
            },
            options: {
                responsive: true, maintainAspectRatio: false,
                interaction: { mode: 'index', intersect: false },
                plugins: {
                    legend: {
                        labels: {
                            color: '#c9d1d9', usePointStyle: true, padding: 16, font: { size: 11 },
                            filter: item => !(item.datasetIndex === 1 && maxDdPct == null),
                        },
                    },
                    tooltip: {
                        backgroundColor: '#1c2129', titleColor: '#e6edf3', bodyColor: '#c9d1d9',
                        borderColor: '#f85149', borderWidth: 1, padding: 10,
                        callbacks: {
                            title: ttTitle,
                            label: c => c.datasetIndex === 0
                                ? '回撤: ' + drawdowns[c.dataIndex].toFixed(2) + '%'
                                : '最大回撤: ' + fmtDrawdown(maxDdPct),
                        },
                    },
                },
                scales: {
                    x: { ticks: { color: '#8b949e', maxTicksLimit: 30, autoSkip: true, font: { size: 9 } }, grid: { color: '#30363d33' } },
                    y: {
                        title: { display: true, text: '回撤 (%)', color: '#8b949e' },
                        ticks: { color: '#8b949e', callback: v => v.toFixed(1) + '%' },
                        grid: { color: '#30363d55' }, max: 0,
                    },
                },
            },
        });
    }

    // ===== 控制台摘要 =====
    console.log('📊 ====== 模型赚钱效应分析 ======');
    console.log('📌 有效交易日:', N);
    console.log('💰 资金模拟总收益率:', totalPortPct == null ? '—' : fmtPct(totalPortPct),
                '| 最大回撤:', fmtDrawdown(maxDdPct));
    console.log('✅ 胜率:', fmtNum(winRate, 1) + '% (' + winCount + '赢/' + lossCount + '亏/' + flatCount + '平)');
    console.log('📈 平均每批收益:', fmtPct(avgReturn));
    console.log('⚖️  盈亏比:', isFinite(profitLossRatio) ? profitLossRatio.toFixed(2) : '∞');
    if (totalPortPct == null) {
        console.log('ℹ️ ' + portEmptyReason + '，累计与回撤类数字不可用');
    } else if (totalPortPct > 0) {
        console.log('🟢 结论: 资金模拟口径下模型呈现正向收益');
    } else if (totalPortPct < 0) {
        console.log('🔴 结论: 资金模拟口径下模型呈现负向收益，需优化');
    } else {
        console.log('⚪ 结论: 资金模拟口径下盈亏平衡');
    }
})();
