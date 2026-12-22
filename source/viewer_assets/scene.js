"use strict";

function decodeArray(encoded, Type) {
  const bytes = Uint8Array.from(atob(encoded), char => char.charCodeAt(0));
  return new Type(bytes.buffer);
}

function decodeMesh(data) {
  return {
    positions: decodeArray(data.vertices, Float32Array),
    triangles: decodeArray(data.triangles, Uint32Array),
    edges: decodeArray(data.edges, Uint32Array),
  };
}

function lineVertices(paths) {
  const segments = [];
  for (const path of paths) {
    for (let i = 1; i < path.length; i++) segments.push(...path[i - 1], ...path[i]);
  }
  return new Float32Array(segments);
}

function sliceMesh(mesh, axis, value) {
  const {positions, triangles} = mesh;
  const segments = [];
  for (let i = 0; i < triangles.length; i += 3) {
    const vertices = [triangles[i] * 3, triangles[i + 1] * 3, triangles[i + 2] * 3];
    const a = positions[vertices[0] + axis], b = positions[vertices[1] + axis], c = positions[vertices[2] + axis];
    if (value < Math.min(a, b, c) || value > Math.max(a, b, c) || (a === value && b === value && c === value)) continue;
    const points = [];
    for (let edge = 0; edge < 3; edge++) {
      const p = vertices[edge], q = vertices[(edge + 1) % 3];
      const dp = positions[p + axis] - value, dq = positions[q + axis] - value;
      if (dp === 0) {
        points.push(Array.from(positions.subarray(p, p + 3)));
      } else if (dp * dq < 0) {
        const ratio = dp / (dp - dq);
        points.push([0, 1, 2].map(k => positions[p + k] + ratio * (positions[q + k] - positions[p + k])));
      }
    }
    if (points.length === 2) segments.push(points);
  }
  return segments;
}

const cameraAngles = {iso: [-.98, .53], top: [0, Math.PI / 2], side: [-Math.PI / 2, 0], front: [Math.PI, 0]};
const layerColors = [[.78, .84, .83], [.24, .82, .73], [.66, .72, .70], [.36, .69, .64]];
const lineColor = [.44, .99, .88];

function cameraAxes(yaw, pitch) {
  const x = Math.cos(yaw), y = Math.sin(yaw), s = Math.sin(pitch), c = Math.cos(pitch);
  return [[-y, x, 0], [-x * s, -y * s, c], [x * c, y * c, s]];
}

function makeRenderer(canvas) {
  const gl = canvas.getContext("webgl2", {alpha: true, antialias: true});
  if (!gl) return wireRenderer(canvas);
  const program = gl.createProgram();
  const shaders = [
    [gl.VERTEX_SHADER, `#version 300 es
      in vec3 point;
      uniform vec3 center, right, up, back, scale;
      uniform vec2 pan;
      out vec3 position;
      void main() {
        position = point - center;
        gl_Position = vec4(dot(position, right) * scale.x + pan.x,
                           dot(position, up) * scale.y + pan.y,
                           -dot(position, back) * scale.z, 1.0);
      }`],
    [gl.FRAGMENT_SHADER, `#version 300 es
      precision highp float;
      in vec3 position;
      uniform vec3 color;
      uniform bool solid;
      out vec4 pixel;
      void main() {
        vec3 dx = dFdx(position), dy = dFdy(position);
        vec3 crossProduct = cross(dx, dy);
        float diffuse = abs(dot(crossProduct / max(length(crossProduct), 1e-20), normalize(vec3(-.22, -.62, 1.))));
        pixel = vec4(color * (solid ? .39 + .61 * diffuse : 1.), 1.);
      }`],
  ];
  for (const [kind, source] of shaders) {
    const shader = gl.createShader(kind);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  const attr = gl.getAttribLocation(program, "point");
  const u = Object.fromEntries(["center", "right", "up", "back", "scale", "pan", "color", "solid"]
    .map(name => [name, gl.getUniformLocation(program, name)]));
  const sectionBuffer = gl.createBuffer();
  let section = null;
  let buffers = new Map();

  function upload(target, data) {
    const buffer = gl.createBuffer();
    gl.bindBuffer(target, buffer);
    gl.bufferData(target, data, gl.STATIC_DRAW);
    return buffer;
  }

  function points(buffer) {
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(attr);
    gl.vertexAttribPointer(attr, 3, gl.FLOAT, false, 0, 0);
  }

  return {
    set(items) {
      const keep = new Map();
      for (const {geometry} of items) {
        if (!buffers.has(geometry)) {
          buffers.set(geometry, {
            vertices: upload(gl.ARRAY_BUFFER, geometry.positions),
            triangles: geometry.triangles && upload(gl.ELEMENT_ARRAY_BUFFER, geometry.triangles),
            edges: geometry.edges && upload(gl.ELEMENT_ARRAY_BUFFER, geometry.edges),
          });
        }
        keep.set(geometry, buffers.get(geometry));
      }
      for (const [key, object] of buffers) {
        if (!keep.has(key)) Object.values(object).forEach(buffer => { if (buffer) gl.deleteBuffer(buffer); });
      }
      buffers = keep;
    },
    draw(items, highlight, view, mode) {
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      const [right, up, back] = view.axes;
      gl.uniform3fv(u.right, right);
      gl.uniform3fv(u.up, up);
      gl.uniform3fv(u.back, back);
      gl.uniform3fv(u.center, view.center);
      gl.uniform3fv(u.scale, view.scale);
      gl.uniform2fv(u.pan, view.pan);
      gl.depthFunc(gl.LEQUAL);
      gl.enable(gl.DEPTH_TEST);
      for (const {geometry, color} of items) {
        if (!geometry.triangles || mode === "edges") continue;
        const object = buffers.get(geometry);
        points(object.vertices);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, object.triangles);
        gl.uniform3fv(u.color, color);
        gl.uniform1i(u.solid, true);
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(1, 1);
        gl.drawElements(gl.TRIANGLES, geometry.triangles.length, gl.UNSIGNED_INT, 0);
        gl.disable(gl.POLYGON_OFFSET_FILL);
      }
      gl.uniform1i(u.solid, false);
      for (const {geometry, color} of items) {
        const object = buffers.get(geometry);
        points(object.vertices);
        if (!geometry.edges) {
          gl.disable(gl.DEPTH_TEST);
          gl.uniform3fv(u.color, lineColor);
          gl.drawArrays(gl.LINES, 0, geometry.positions.length / 3);
          gl.enable(gl.DEPTH_TEST);
        } else if (mode !== "surface") {
          gl.uniform3fv(u.color, mode === "both" ? color.map(value => value * .55) : color);
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, object.edges);
          gl.drawElements(gl.LINES, geometry.edges.length, gl.UNSIGNED_INT, 0);
        }
      }
      if (highlight.length) {
        gl.disable(gl.DEPTH_TEST);
        points(sectionBuffer);
        if (section !== highlight) {
          gl.bufferData(gl.ARRAY_BUFFER, highlight, gl.DYNAMIC_DRAW);
          section = highlight;
        }
        gl.uniform3fv(u.color, lineColor);
        gl.drawArrays(gl.LINES, 0, highlight.length / 3);
      }
    },
  };
}

function wireRenderer(canvas) {
  const ctx = canvas.getContext("2d");
  return {
    wireOnly: true,
    set() {},
    draw(items, highlight, view) {
      if (!ctx) return;
      const w = canvas.width / 2, h = canvas.height / 2;
      ctx.clearRect(0, 0, w * 2, h * 2);
      const [right, up] = view.axes;
      function drawLines(positions, indices, color) {
        const count = indices ? indices.length : positions.length / 3;
        const step = 2 * Math.max(1, Math.ceil(count / 100000));
        ctx.strokeStyle = `rgb(${color.map(value => Math.round(value * 255)).join(",")})`;
        ctx.beginPath();
        for (let i = 0; i < count; i += step) {
          for (let end = 0; end < 2; end++) {
            const index = (indices ? indices[i + end] : i + end) * 3;
            const x = positions[index] - view.center[0], y = positions[index + 1] - view.center[1];
            const z = positions[index + 2] - view.center[2];
            const sx = (1 + (x * right[0] + y * right[1] + z * right[2]) * view.scale[0] + view.pan[0]) * w;
            const sy = (1 - (x * up[0] + y * up[1] + z * up[2]) * view.scale[1] - view.pan[1]) * h;
            if (end) ctx.lineTo(sx, sy);
            else ctx.moveTo(sx, sy);
          }
        }
        ctx.stroke();
      }
      for (const {geometry, color} of items) drawLines(geometry.positions, geometry.edges, color);
      drawLines(highlight, null, lineColor);
    },
  };
}

class Scene {
  constructor(canvas, onOrbit) {
    this.canvas = canvas;
    this.renderer = makeRenderer(canvas);
    this.items = [];
    this.highlight = new Float32Array();
    this.mode = "surface";
    this.align("iso");
    this.fit([]);
    new ResizeObserver(() => this.request()).observe(canvas);
    let drag;
    canvas.addEventListener("pointerdown", event => {
      canvas.setPointerCapture(event.pointerId);
      drag = {id: event.pointerId, x: event.clientX, y: event.clientY, pan: event.shiftKey || event.button !== 0};
    });
    canvas.addEventListener("pointermove", event => {
      if (drag?.id !== event.pointerId) return;
      const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
      if (drag.pan) this.move(dx, dy);
      else {
        this.orbit(-dx * .009, dy * .009);
        onOrbit();
      }
      Object.assign(drag, {x: event.clientX, y: event.clientY});
    });
    canvas.addEventListener("lostpointercapture", event => { if (drag?.id === event.pointerId) drag = null; });
    canvas.addEventListener("contextmenu", event => event.preventDefault());
    canvas.addEventListener("wheel", event => {
      event.preventDefault();
      this.zoomBy(Math.exp(-Math.max(-160, Math.min(160, event.deltaY)) * .003));
    }, {passive: false});
    canvas.addEventListener("keydown", event => {
      const arrows = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]};
      if (arrows[event.key]) {
        const [x, y] = arrows[event.key];
        if (event.shiftKey) this.move(x * 16, y * 16);
        else {
          this.orbit(x * .12, -y * .12);
          onOrbit();
        }
      } else if (["+","=","-","−"].includes(event.key)) this.zoomBy(["+","="].includes(event.key) ? 1.15 : 1 / 1.15);
      else return;
      event.preventDefault();
    });
  }

  align(name) {
    [this.yaw, this.pitch] = cameraAngles[name];
    this.request();
  }

  orbit(x, y) {
    this.yaw += x;
    this.pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, this.pitch + y));
    this.request();
  }

  move(x, y) {
    this.pan[0] += 2 * x / this.canvas.clientWidth;
    this.pan[1] -= 2 * y / this.canvas.clientHeight;
    this.request();
  }

  zoomBy(factor) {
    this.zoom = Math.max(.2, Math.min(80, this.zoom * factor));
    this.request();
  }

  fit(bounds) {
    const min = [0, 1, 2].map(i => bounds.length ? Math.min(...bounds.map(bound => bound[0][i])) : -1);
    const max = [0, 1, 2].map(i => bounds.length ? Math.max(...bounds.map(bound => bound[1][i])) : 1);
    this.center = min.map((value, i) => (value + max[i]) / 2);
    this.radius = Math.max(Math.hypot(...max.map((value, i) => value - min[i])) / 2, 1e-9);
    this.pan = [0, 0];
    this.zoom = 1;
    this.request();
  }

  set(items) {
    this.items = items;
    this.renderer.set(items);
    this.request();
  }

  request() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      const {clientWidth: width, clientHeight: height} = this.canvas;
      if (!width || !height || !this.renderer) return;
      const dpi = Math.min(devicePixelRatio || 1, 2);
      if (this.canvas.width !== Math.round(width * dpi)) this.canvas.width = Math.round(width * dpi);
      if (this.canvas.height !== Math.round(height * dpi)) this.canvas.height = Math.round(height * dpi);
      const scale = .9 * this.zoom * Math.min(width, height) / this.radius;
      this.renderer.draw(this.items, this.highlight, {
        axes: cameraAxes(this.yaw, this.pitch), center: this.center, pan: this.pan,
        scale: [scale / width, scale / height, .55 / this.radius],
      }, this.mode);
    });
  }
}
