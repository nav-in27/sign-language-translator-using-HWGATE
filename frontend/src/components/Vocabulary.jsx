import React, {useState} from 'react';

export default function Vocabulary({catalog, active, onClose}) {
  const [profile, setProfile] = useState(active);
  const items=catalog[profile] || [];
  const labels={default:'Base',extended:'INCLUDE lab',signers:'Hands lab',continuous:'Continuous lab',spelling:'Fingerspelling'};
  const [filter,setFilter] = useState("");
  const query = filter.trim().toLowerCase();
  const found = items.filter(x => [x.gloss, x.original, x.english, x.source, ...(x.alternatives || [])]
    .some(v => v?.toLowerCase().includes(query)));
  return <div className="apple-modal-overlay" onClick={onClose}>
    <section role="dialog" aria-modal="true" aria-label="Vocabulary explorer" className="apple-modal-card vocabulary"
      onClick={e => e.stopPropagation()} onKeyDown={e => {if (e.key === "Escape") onClose();}}>
      <div className="modal-header-row">
        <div><h3 className="modal-title">Vocabulary explorer</h3>
          <p className="modal-sub">{labels[profile]} · {found.length} of {items.length} trained labels</p></div>
        <button className="modal-close-btn" onClick={onClose} aria-label="Close vocabulary">×</button>
      </div>
      <div className="catalog-tools">
      <select aria-label="Browse model vocabulary" value={profile} className="profile-select"
        onChange={e => setProfile(e.target.value)}>
        {Object.entries(catalog).map(([k,values]) =>
          <option key={k} value={k}>{labels[k]} ({values.length}){k === active ? " / active" : ""}</option>)}
      </select>
      <input autoFocus type="search" value={filter} placeholder="Search gloss, meaning or dataset"
        aria-label="Search vocabulary" onChange={e => setFilter(e.target.value)} />
      </div>
      <small>Browsing another model leaves the camera unchanged. Recall uses validation clips. Training counts for sequence models count token occurrences.
        All live results require review.</small>
      <div className="vocabulary-list">
        {found.map(v => <article key={v.index}>
          <div><strong>{v.gloss === " " ? "SPACE" : v.gloss}</strong>
            <span className="vocab-detail">{v.english} · #{v.index} · {v.status}</span></div>
          <div><span>{v.train_count ?? "Unknown"} training examples</span>
            <span className="vocab-detail">{v.recall == null ? "No class evaluation" :
              `Recall ${(v.recall*100).toFixed(1)}% on ${v.validation_n} clips`}</span></div>
          {v.reference?.startsWith("https://") ?
            <a href={v.reference} target="_blank" rel="noreferrer">{v.source} ↗</a> : <span>{v.source}</span>}
        </article>)}
        {!found.length && <p>No matching trained label in this model.</p>}
      </div>
    </section>
  </div>
}
