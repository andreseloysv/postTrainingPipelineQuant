// Where runs come from: files recorded earlier (always there, also on a static host), and the local
// server, if there is one, with its stored runs and the one that is running now.

const json = async (path, options) => {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new Error(body?.detail ?? `${path} answered ${response.status}`);
  return body;
};

export class Source {
  async open() {
    const exported = "static" in document.documentElement.dataset; // see `reflexive export`
    const [recorded, server] = await Promise.all([
      json("recorded/index.json").catch(() => []),
      exported ? null : json("api/state").catch(() => null),
    ]);
    this.recorded = recorded;
    this.server = server;
    return this;
  }

  /** [{ id, name, live }] for the picker, the running one first. */
  async runs() {
    const stored = this.server ? await json("api/runs") : [];
    return [
      ...stored.filter((run) => run.status === "running").map((run) => ({ id: String(run.id), name: `${run.name}, running now`, live: true })),
      ...this.recorded.map(({ file, name }) => ({ id: file, name: `${name}, recorded`, live: false })),
      ...stored.filter((run) => run.status !== "running" && run.events > 5).map((run) => ({ id: String(run.id), name: `${run.name}, run ${run.id}`, live: false })),
    ];
  }

  async events(id) {
    if (this.recorded.some(({ file }) => file === id)) {
      const response = await fetch(`recorded/${id}`);
      if (!response.ok) throw new Error(`The recording ${id} is missing.`);
      const packed = id.endsWith(".gz") && !response.headers.get("content-encoding");
      const text = packed ? await new Response(response.body.pipeThrough(new DecompressionStream("gzip"))).text() : await response.text();
      return JSON.parse(text).events;
    }
    return json(`api/runs/${id}/events`);
  }

  /** Streams the events of a running run; reconnects and fills the gap if the connection drops. */
  follow(id, last, onEvent) {
    let closed = false;
    let socket;
    let seq = last;
    const connect = () => {
      socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${location.pathname.replace(/[^/]*$/, "")}api/live?run=${id}&after=${seq}`);
      socket.onmessage = ({ data }) => {
        const event = JSON.parse(data);
        if (event.seq) seq = event.seq;
        onEvent(event);
      };
      socket.onclose = () => !closed && setTimeout(connect, 1000);
    };
    connect();
    return () => {
      closed = true;
      socket.close();
    };
  }

  start(config) {
    return json("api/runs", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ config }) });
  }

  stop() {
    return json("api/stop", { method: "POST" });
  }
}
