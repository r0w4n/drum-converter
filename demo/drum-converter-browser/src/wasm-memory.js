// Capture WebAssembly.Memory instances in the current realm so the page or the
// worker can report the observable WASM linear memory high-water mark.

export function installWasmMemoryCapture(target = globalThis) {
  if (target.__wasmMemories) return target.__wasmMemories;
  const memories = [];
  target.__wasmMemories = memories;
  const OriginalMemory = target.WebAssembly.Memory;
  function WrappedMemory(...args) {
    const memory = new OriginalMemory(...args);
    memories.push(memory);
    return memory;
  }
  WrappedMemory.prototype = OriginalMemory.prototype;
  target.WebAssembly.Memory = WrappedMemory;

  const capture = (result) => {
    try {
      const instance = result && result.instance ? result.instance : result;
      if (instance?.exports?.memory instanceof target.WebAssembly.Memory) {
        memories.push(instance.exports.memory);
      }
    } catch {
      // Ignore non-instantiation results.
    }
    return result;
  };
  for (const name of ["instantiate", "instantiateStreaming"]) {
    const original = target.WebAssembly[name];
    if (!original) continue;
    target.WebAssembly[name] = async function (...args) {
      return capture(await original.apply(this, args));
    };
  }
  return memories;
}

export function wasmMemoryBytes(target = globalThis) {
  let max = 0;
  for (const memory of target.__wasmMemories || []) {
    try {
      max = Math.max(max, memory.buffer.byteLength);
    } catch {
      // Detached or closed memory.
    }
  }
  return max || null;
}
