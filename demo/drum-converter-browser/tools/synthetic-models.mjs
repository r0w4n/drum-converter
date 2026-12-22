// Deterministic synthetic ONNX identity models for browser plumbing checks.
//
// These are NOT the Open-Unmix or ADTOF weights and say nothing about musical
// accuracy. They exist so the browser smoke can exercise the real ONNX Runtime
// path (file selection, manifest integrity, worker inference, WAV/MIDI
// downloads) on machines where the licensed weights are absent. The bytes are
// a hand-encoded minimal ONNX graph (Identity) with the shapes the page sends.

function varint(value) {
  const bytes = [];
  let v = value;
  while (v >= 0x80) {
    bytes.push((v & 0x7f) | 0x80);
    v = Math.floor(v / 128);
  }
  bytes.push(v);
  return Buffer.from(bytes);
}

function fieldVarint(field, value) {
  return Buffer.concat([varint((field << 3) | 0), varint(value)]);
}

function lengthDelimited(field, payload) {
  const body = Buffer.isBuffer(payload) ? payload : Buffer.from(payload);
  return Buffer.concat([varint((field << 3) | 2), varint(body.length), body]);
}

function stringField(field, value) {
  return lengthDelimited(field, Buffer.from(value, "utf8"));
}

function dimension(value) {
  return typeof value === "number"
    ? fieldVarint(1, value) // dim_value
    : stringField(2, value); // dim_param
}

function tensorType(dims, elemType = 1 /* FLOAT */) {
  const shape = Buffer.concat(dims.map((dim) => lengthDelimited(1, dimension(dim))));
  const tensor = Buffer.concat([
    fieldVarint(1, elemType),
    lengthDelimited(2, shape),
  ]);
  return lengthDelimited(1, tensor); // TypeProto.tensor_type
}

function valueInfo(name, dims) {
  return Buffer.concat([
    stringField(1, name),
    lengthDelimited(2, tensorType(dims)),
  ]);
}

/**
 * Build a minimal ONNX model with one Identity node.
 *
 * @param {{inputName:string, outputName:string, dims:Array<number|string>}} spec
 * @returns {Buffer} deterministic ONNX ModelProto bytes
 */
export function identityOnnx({ inputName = "input", outputName = "output", dims }) {
  const node = Buffer.concat([
    stringField(1, inputName), // NodeProto.input
    stringField(2, outputName), // NodeProto.output
    stringField(3, "identity"), // NodeProto.name
    stringField(4, "Identity"), // NodeProto.op_type
  ]);
  const graph = Buffer.concat([
    lengthDelimited(1, node),
    stringField(2, "synthetic-identity"),
    lengthDelimited(11, valueInfo(inputName, dims)),
    lengthDelimited(12, valueInfo(outputName, dims)),
  ]);
  const opset = fieldVarint(2, 17); // OperatorSetIdProto.version
  return Buffer.concat([
    fieldVarint(1, 8), // ModelProto.ir_version
    stringField(2, "drum-converter-synthetic"),
    stringField(6, "Synthetic identity model for browser plumbing smoke only; not a Drum Converter model."),
    lengthDelimited(7, graph),
    lengthDelimited(8, opset),
  ]);
}

function int64Initializer(name, values) {
  const raw = Buffer.alloc(values.length * 8);
  values.forEach((value, index) => raw.writeBigInt64LE(BigInt(value), index * 8));
  const dims = Buffer.concat([fieldVarint(1, values.length)]);
  return Buffer.concat([
    dims,
    fieldVarint(2, 7), // TensorProto.DataType.INT64
    stringField(8, name),
    lengthDelimited(9, raw), // TensorProto.raw_data
  ]);
}

/**
 * Minimal ONNX graph matching the SCNet export contract.
 *
 * It reshapes `mix` [1, channels, samples] to [1, 1, channels, samples] and
 * expands it to `stems` [1, sources, channels, samples]. It is plumbing for the
 * inference harness, not an SCNet model: the values are copies, not separated
 * audio.
 *
 * @param {{seconds?:number, sampleRate?:number, channels?:number, sources?:number}} [spec]
 * @returns {Buffer} deterministic ONNX ModelProto bytes
 */
export function scnetContractOnnx({
  seconds = 3,
  sampleRate = 44100,
  channels = 2,
  sources = 4,
} = {}) {
  const samples = Math.round(seconds * sampleRate);
  const reshape = Buffer.concat([
    stringField(1, "mix"),
    stringField(1, "reshape_shape"),
    stringField(2, "flat"),
    stringField(3, "scnet-contract-reshape"),
    stringField(4, "Reshape"),
  ]);
  const expand = Buffer.concat([
    stringField(1, "flat"),
    stringField(1, "target_shape"),
    stringField(2, "stems"),
    stringField(3, "scnet-contract-expand"),
    stringField(4, "Expand"),
  ]);
  const graph = Buffer.concat([
    lengthDelimited(1, reshape),
    lengthDelimited(1, expand),
    stringField(2, "synthetic-scnet-contract"),
    lengthDelimited(5, int64Initializer("reshape_shape", [1, 1, channels, samples])),
    lengthDelimited(5, int64Initializer("target_shape", [1, sources, channels, samples])),
    lengthDelimited(11, valueInfo("mix", [1, channels, samples])),
    lengthDelimited(12, valueInfo("stems", [1, sources, channels, samples])),
  ]);
  const opset = fieldVarint(2, 18);
  return Buffer.concat([
    fieldVarint(1, 8), // ModelProto.ir_version
    stringField(2, "drum-converter-synthetic-scnet"),
    stringField(6, "Synthetic SCNet shape contract for the WASM inference harness; not a Drum Converter model."),
    lengthDelimited(7, graph),
    lengthDelimited(8, opset),
  ]);
}

/**
 * The two models the page loads, with the tensor shapes it sends.
 *
 * @returns {{drums: Buffer, adtof: Buffer}}
 */
export function syntheticModels() {
  return {
    // separation.js sends [1, channels, 2049, frames].
    drums: identityOnnx({ dims: [1, "channels", 2049, "frames"] }),
    // adtof/inference.js sends [1, frames, 84, 1].
    adtof: identityOnnx({ dims: [1, "frames", 84, 1] }),
  };
}
