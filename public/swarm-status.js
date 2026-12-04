function receives(receiver, sender) {
  return receiver.swarm.peers.some(peer => peer.id === sender.boardId);
}

export function classifyExchange(a, b) {
  if (!a.swarm || !b.swarm || !Number.isInteger(a.boardId) || !Number.isInteger(b.boardId)) {
    return 'unknown';
  }
  if (!Number.isInteger(a.swarm.networkId) || a.swarm.networkId !== b.swarm.networkId) {
    return 'network';
  }
  if (!a.swarm.bridge || !b.swarm.bridge) return 'bridge';
  const atA = receives(a, b);
  const atB = receives(b, a);
  if (atA && atB) return 'both';
  if (atA) return 'toA';
  if (atB) return 'toB';
  return 'none';
}
