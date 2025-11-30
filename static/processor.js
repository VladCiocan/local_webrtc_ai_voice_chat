class PCMProcessor extends AudioWorkletProcessor {
    constructor(options) {
        super();
        this.port.onmessage = (event) => {};
    }

    process(inputs, outputs, parameters) {
        const input = inputs[0];
        if (input.length > 0) {
            const samples = input[0];
            const buffer = new Float32Array(samples.length);
            buffer.set(samples);
            this.port.postMessage(buffer, [buffer.buffer]);
        }
        return true;
    }
}

registerProcessor("pcm-processor", PCMProcessor);
