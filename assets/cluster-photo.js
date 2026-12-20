// Keep demo reference photos separate from measured frames and model inputs.
function clusterPhoto(row, observations) {
  if (!row) return null;
  if (row.source === 'synthetic') {
    const examples = {
      sp_a_thrush: ['media/mission/CX-ADED40E2.jpg', 'Thrush'],
      sp_b_warbler: ['assets/warbler.jpg', 'Warbler'],
      sp_c_frog: ['assets/frog.jpg', 'Frog'],
      sp_d_cicada: ['assets/cicada.jpg', 'Cicada']
    };
    const example = examples[row.nearest_known_label];
    if (example) return {url:example[0], caption:example[1] + ' · Reference photo', reference:true};
  }
  if (row.image_url) {
    const reference = Boolean(row.media_credit || row.real_media_credit || row.ref_obs_id);
    return {url:row.image_url, caption:reference?'Reference photo':row.source==='synthetic'?'Synthetic frame':row.obs_id, reference};
  }
  const peer = row.cluster_id && observations.find(o=>o.cluster_id===row.cluster_id && o.image_url);
  if (!peer) return null;
  const photo = clusterPhoto(peer, observations);
  return {...photo, caption:'Cluster member · '+peer.obs_id, peer:true};
}
