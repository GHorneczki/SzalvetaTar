export function CatalogGridSkeleton({ count = 10 }: { count?: number }) {
  return (
    <div className="napkin-grid" aria-label="Betöltés...">
      {Array.from({ length: count }).map((_, idx) => (
        <div key={idx} className="napkin-card skeleton-card" aria-hidden="true">
          <div className="skeleton-shimmer skeleton-img" />
          <div className="napkin-card-body">
            <div className="skeleton-shimmer skeleton-line skeleton-line-lg" />
            <div className="skeleton-shimmer skeleton-line skeleton-line-sm" />
            <div className="skeleton-chips">
              <div className="skeleton-shimmer skeleton-chip" />
              <div className="skeleton-shimmer skeleton-chip" />
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}

export function BoxTableSkeleton({ rows = 8 }: { rows?: number }) {
  return (
    <div className="table-wrap" aria-label="Betöltés...">
      <table>
        <thead>
          <tr>
            <th>Kód</th>
            <th>Polc</th>
            <th>Méret / Anyag</th>
            <th>Mátrix / Szél</th>
            <th>Témák</th>
            <th>Darab</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {Array.from({ length: rows }).map((_, idx) => (
            <tr key={idx} aria-hidden="true">
              <td><div className="skeleton-shimmer skeleton-line" style={{ width: 42 }} /></td>
              <td><div className="skeleton-shimmer skeleton-line" style={{ width: 120 }} /></td>
              <td><div className="skeleton-shimmer skeleton-line" style={{ width: 64 }} /></td>
              <td><div className="skeleton-shimmer skeleton-line" style={{ width: 96 }} /></td>
              <td><div className="skeleton-shimmer skeleton-line" style={{ width: 140 }} /></td>
              <td><div className="skeleton-shimmer skeleton-line" style={{ width: 32 }} /></td>
              <td><div className="skeleton-shimmer skeleton-line" style={{ width: 58 }} /></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function DetailFormSkeleton() {
  return (
    <div className="detail-skeleton" aria-label="Betöltés...">
      <div className="skeleton-shimmer skeleton-line" style={{ width: "45%", height: 14 }} />
      <div className="skeleton-shimmer skeleton-box" />
      <div className="skeleton-shimmer skeleton-box" />
      <div className="skeleton-chips">
        <div className="skeleton-shimmer skeleton-chip" />
        <div className="skeleton-shimmer skeleton-chip" />
        <div className="skeleton-shimmer skeleton-chip" />
        <div className="skeleton-shimmer skeleton-chip" />
      </div>
      <div className="skeleton-shimmer skeleton-box" style={{ height: 56 }} />
      <div className="skeleton-shimmer skeleton-box" style={{ height: 72 }} />
    </div>
  );
}
