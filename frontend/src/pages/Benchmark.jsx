import React, { useEffect, useMemo, useState } from 'react';
import { API_BASE_URL } from '../config';
import '../index.css';

const percent = (val) => val == null ? '—' : `${(val * 100).toFixed(2)}%`;

function MetricCard({ title, value, subtitle, best, highlight }) {
  return (
    <div className={`metric-card ${best ? 'best-model' : ''} ${highlight ? 'highlight-metric' : ''}`}>
      <span className="metric-label">{title}</span>
      <strong className="metric-value">{value}</strong>
      {subtitle && <span className="metric-sub">{subtitle}</span>}
    </div>
  );
}

function Benchmark() {
  const [comparisonData, setComparisonData] = useState(null);
  const [selectedModel, setSelectedModel] = useState('AC-HWGATE (Production SOTA)');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadData = async () => {
    setLoading(true);
    try {
      const compRes = await fetch(`${API_BASE_URL}/benchmark/comparison`, { cache: 'no-store' });
      if (!compRes.ok) throw new Error('Failed loading benchmark comparison');
      const comp = await compRes.json();
      setComparisonData(comp);
      setError('');
    } catch (err) {
      setError(err.message || 'Error loading benchmark data');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const modelsList = useMemo(() => {
    return comparisonData?.models || [];
  }, [comparisonData]);

  const activeModelSummary = useMemo(() => {
    return modelsList.find(m => m.model_name === selectedModel) || modelsList[0] || null;
  }, [modelsList, selectedModel]);

  return (
    <div className="benchmark-dashboard-container">
      {/* Header */}
      <header className="benchmark-header">
        <div className="header-title-row">
          <div>
            <h1 className="benchmark-main-title">MODEL COMPARISON &amp; BENCHMARK DASHBOARD</h1>
            <p className="benchmark-subtitle">
              Historical experiments only. Live accuracy and signer independence are unverified.
            </p>
          </div>
          <button className="refresh-btn" onClick={loadData} disabled={loading}>
            {loading ? 'Evaluating...' : '↻ Refresh Data'}
          </button>
        </div>

        {/* Model Tabs */}
        {modelsList.length > 0 && (
          <div className="model-tabs-bar" role="tablist">
            {modelsList.map(m => (
              <button
                key={m.model_name}
                className={`model-tab ${selectedModel === m.model_name ? 'active' : ''}`}
                onClick={() => setSelectedModel(m.model_name)}
                role="tab"
                aria-selected={selectedModel === m.model_name}
              >
                <span className="tab-name">{m.model_name}</span>
                <span className="tab-acc">{(m.top1_accuracy * 100).toFixed(1)}%</span>
              </button>
            ))}
          </div>
        )}
      </header>

      {error && <div className="benchmark-alert error">{error}</div>}
      {loading && !comparisonData && <div className="benchmark-alert loading">Loading benchmark evaluation...</div>}

      {activeModelSummary && (
        <section className="summary-cards-section">
          <div className="metrics-grid">
            <MetricCard
              title="Top-1 Accuracy"
              value={percent(activeModelSummary.top1_accuracy)}
              subtitle={`${activeModelSummary.sample_count} test sequences`}
              best={selectedModel.includes('Production SOTA') || activeModelSummary.top1_accuracy >= 0.91}
              highlight
            />
            <MetricCard
              title="Top-5 Accuracy"
              value={percent(activeModelSummary.top5_accuracy)}
              subtitle="Rank-5 coverage"
            />
            <MetricCard
              title="Macro F1 Score"
              value={percent(activeModelSummary.macro_f1)}
              subtitle={`Macro Prec: ${percent(activeModelSummary.macro_precision)}`}
            />
            <MetricCard
              title="Weighted F1"
              value={percent(activeModelSummary.weighted_f1)}
              subtitle={`Macro Rec: ${percent(activeModelSummary.macro_recall)}`}
            />
            <MetricCard
              title="Inference Latency"
              value={`${activeModelSummary.mean_latency_ms} ms`}
              subtitle={`p50: ${activeModelSummary.p50_latency_ms}ms · p95: ${activeModelSummary.p95_latency_ms}ms`}
            />
            <MetricCard
              title="Throughput (FPS)"
              value={`${activeModelSummary.throughput_fps}`}
              subtitle="Sustained real-time FPS"
            />
            <MetricCard
              title="Parameters &amp; Size"
              value={`${(activeModelSummary.parameters / 1000).toFixed(0)}k params`}
              subtitle={`Artifact: ${activeModelSummary.artifact_size_mb} MB`}
            />
          </div>
        </section>
      )}

      {/* Side-by-Side Model Comparison Table */}
      <section className="section-card">
        <div className="section-header">
          <h2>Rigorous Model Comparison (Identical Test Split)</h2>
          <span className="badge-pill">Clean Held-Out Split</span>
        </div>
        <div className="table-responsive">
          <table className="comparison-table">
            <thead>
              <tr>
                <th>Model Architecture</th>
                <th>Classes</th>
                <th>Top-1 Acc</th>
                <th>Top-5 Acc</th>
                <th>Macro F1</th>
                <th>Weighted F1</th>
                <th>Macro Prec</th>
                <th>Macro Rec</th>
                <th>Mean Latency</th>
                <th>p95 Latency</th>
                <th>FPS</th>
                <th>Parameters</th>
                <th>Artifact Size</th>
              </tr>
            </thead>
            <tbody>
              {modelsList.map(m => {
                const isSelected = m.model_name === selectedModel;
                const isSota = m.model_name.includes('Production SOTA');
                return (
                  <tr
                    key={m.model_name}
                    className={`${isSelected ? 'selected-row' : ''} ${isSota ? 'sota-row' : ''}`}
                    onClick={() => setSelectedModel(m.model_name)}
                    style={{ cursor: 'pointer' }}
                  >
                    <td>
                      <strong>{m.model_name}</strong>
                      {isSota && <span className="sota-badge">HISTORICAL</span>}
                    </td>
                    <td>{m.num_classes}</td>
                    <td><span className="metric-cell-bold">{percent(m.top1_accuracy)}</span></td>
                    <td>{percent(m.top5_accuracy)}</td>
                    <td><span className="metric-cell-bold">{percent(m.macro_f1)}</span></td>
                    <td>{percent(m.weighted_f1)}</td>
                    <td>{percent(m.macro_precision)}</td>
                    <td>{percent(m.macro_recall)}</td>
                    <td>{m.mean_latency_ms} ms</td>
                    <td>{m.p95_latency_ms} ms</td>
                    <td><span className="fps-cell">{m.throughput_fps}</span></td>
                    <td>{Number(m.parameters).toLocaleString()}</td>
                    <td>{m.artifact_size_mb} MB</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Visual Analytics Charts */}
      <section className="section-card">
        <div className="section-header">
          <h2>Visual Analytics: Accuracy, F1 &amp; Efficiency Across Architectures</h2>
        </div>
        <div className="charts-grid">
          {/* Chart 1: Top-1 vs Macro F1 */}
          <div className="chart-box">
            <h3>Top-1 Accuracy vs Macro F1 Score</h3>
            <div className="model-bars-container">
              {modelsList.map(m => (
                <div className="model-bar-item" key={m.model_name}>
                  <div className="bar-header">
                    <span className="bar-label">{m.model_name}</span>
                    <span className="bar-val">{percent(m.top1_accuracy)} (F1: {percent(m.macro_f1)})</span>
                  </div>
                  <div className="stacked-tracks">
                    <div className="track-bar">
                      <div
                        className="track-fill acc"
                        style={{ width: `${Math.min(100, m.top1_accuracy * 100)}%` }}
                        title={`Accuracy: ${percent(m.top1_accuracy)}`}
                      />
                    </div>
                    <div className="track-bar f1">
                      <div
                        className="track-fill f1"
                        style={{ width: `${Math.min(100, m.macro_f1 * 100)}%` }}
                        title={`Macro F1: ${percent(m.macro_f1)}`}
                      />
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Chart 2: Latency & Throughput */}
          <div className="chart-box">
            <h3>Inference Latency &amp; Sustained Throughput (FPS)</h3>
            <div className="model-bars-container">
              {modelsList.map(m => {
                const maxFps = Math.max(...modelsList.map(x => x.throughput_fps || 1));
                const fpsPct = Math.min(100, ((m.throughput_fps || 0) / maxFps) * 100);
                return (
                  <div className="model-bar-item" key={m.model_name}>
                    <div className="bar-header">
                      <span className="bar-label">{m.model_name}</span>
                      <span className="bar-val">{m.mean_latency_ms} ms · {m.throughput_fps} FPS</span>
                    </div>
                    <div className="track-bar fps">
                      <div
                        className="track-fill fps"
                        style={{ width: `${fpsPct}%` }}
                        title={`${m.throughput_fps} FPS`}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}

export default Benchmark;
