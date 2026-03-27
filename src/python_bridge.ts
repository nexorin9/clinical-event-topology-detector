/**
 * Python-Node.js Bridge Module
 *
 * TypeScript wrapper for calling Python CLI via bridge.py subprocess.
 * Provides clean API for spawning Python processes, parsing JSON output,
 * and handling streaming output.
 */

import { spawn, ChildProcess } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import { EventEmitter } from 'events';

export interface BridgeOptions {
  cwd?: string;
  env?: Record<string, string>;
  timeout?: number;
  pythonPath?: string;
}

export interface ProgressEvent {
  line: string;
  timestamp: Date;
}

export interface AnalyzeOptions {
  input: string;
  output: string;
  apiKey?: string;
  format?: 'json' | 'html' | 'text';
  visualization?: boolean;
  noCache?: boolean;
  verbose?: boolean;
}

export interface BridgeResult {
  exitCode: number;
  success: boolean;
  result?: Record<string, unknown>;
  error?: string;
  stdout: string;
  stderr: string;
}

/**
 * PythonProcess - Manages Python CLI subprocess lifecycle
 */
export class PythonProcess extends EventEmitter {
  private process: ChildProcess | null = null;
  private stdoutBuffer: string = '';
  private stderrBuffer: string = '';
  private options: BridgeOptions;
  private isRunning: boolean = false;

  constructor(options: BridgeOptions = {}) {
    super();
    this.options = options;
  }

  /**
   * Get the Python executable path
   */
  private getPythonPath(): string {
    return this.options.pythonPath || 'python';
  }

  /**
   * Run the Python CLI with given arguments
   */
  async run(args: string[]): Promise<{ stdout: string; stderr: string; exitCode: number }> {
    return new Promise((resolve, reject) => {
      const pythonPath = this.getPythonPath();
      const cliArgs = ['-m', 'src.bridge', ...args];

      // Build environment
      const env = {
        ...process.env,
        ...this.options.env,
      };

      // Spawn process
      this.process = spawn(pythonPath, cliArgs, {
        cwd: this.options.cwd || process.cwd(),
        env,
        shell: true,
        stdio: ['pipe', 'pipe', 'pipe'],
      });

      this.isRunning = true;
      this.stdoutBuffer = '';
      this.stderrBuffer = '';

      const timeout = this.options.timeout;

      // Set up timeout
      let timeoutId: NodeJS.Timeout | null = null;
      if (timeout && timeout > 0) {
        timeoutId = setTimeout(() => {
          if (this.process) {
            this.process.kill('SIGTERM');
            reject(new Error(`Process timed out after ${timeout}ms`));
          }
        }, timeout);
      }

      this.process.stdout?.on('data', (data: Buffer) => {
        const line = data.toString();
        this.stdoutBuffer += line;
        this.emit('stdout', line);
      });

      this.process.stderr?.on('data', (data: Buffer) => {
        const line = data.toString();
        this.stderrBuffer += line;
        this.emit('stderr', line);
      });

      this.process.on('close', (code: number | null) => {
        this.isRunning = false;
        if (timeoutId) {
          clearTimeout(timeoutId);
        }
        resolve({
          stdout: this.stdoutBuffer,
          stderr: this.stderrBuffer,
          exitCode: code || 0,
        });
      });

      this.process.on('error', (err: Error) => {
        this.isRunning = false;
        if (timeoutId) {
          clearTimeout(timeoutId);
        }
        reject(err);
      });
    });
  }

  /**
   * Kill the running process
   */
  kill(): void {
    if (this.process && this.isRunning) {
      this.process.kill('SIGTERM');
      this.isRunning = false;
    }
  }

  /**
   * Check if process is running
   */
  get running(): boolean {
    return this.isRunning;
  }
}

/**
 * Parse JSON from string, handling various formats
 */
function parseJsonOutput(output: string): Record<string, unknown> | null {
  if (!output.trim()) {
    return null;
  }

  // Try direct parse
  try {
    return JSON.parse(output);
  } catch {
    // Try to find JSON object
  }

  // Find JSON object pattern
  const jsonStart = output.indexOf('{');
  if (jsonStart !== -1) {
    let depth = 0;
    let jsonEnd = jsonStart;
    for (let i = jsonStart; i < output.length; i++) {
      if (output[i] === '{') {
        depth++;
      } else if (output[i] === '}') {
        depth--;
        if (depth === 0) {
          jsonEnd = i + 1;
          break;
        }
      }
    }

    const jsonStr = output.substring(jsonStart, jsonEnd);
    try {
      return JSON.parse(jsonStr);
    } catch {
      // Continue
    }
  }

  return null;
}

/**
 * PythonBridge - Main bridge class for Python CLI interaction
 */
export class PythonBridge {
  private options: BridgeOptions;

  constructor(options: BridgeOptions = {}) {
    this.options = options;
  }

  /**
   * Run analyze command
   */
  async analyze(options: AnalyzeOptions): Promise<BridgeResult> {
    const args: string[] = [
      'run-analyze',
      '--input', options.input,
      '--output', options.output,
    ];

    if (options.format) {
      args.push('--format', options.format);
    }

    if (options.visualization === false) {
      args.push('--no-viz');
    }

    if (options.noCache) {
      args.push('--no-cache');
    }

    if (options.verbose) {
      args.push('--verbose');
    }

    if (options.apiKey) {
      args.push('--api-key', options.apiKey);
    }

    return this.run(args);
  }

  /**
   * Run Python CLI with arguments
   */
  async run(args: string[], onProgress?: (line: string) => void): Promise<BridgeResult> {
    const process = new PythonProcess(this.options);
    const stdoutLines: string[] = [];
    const stderrLines: string[] = [];

    process.on('stdout', (line: string) => {
      stdoutLines.push(line);
      if (onProgress) {
        onProgress(line);
      }
    });

    process.on('stderr', (line: string) => {
      stderrLines.push(line);
    });

    try {
      const { stdout, stderr, exitCode } = await process.run(args);
      const result = parseJsonOutput(stdout);

      return {
        exitCode,
        success: exitCode === 0 && result !== null,
        result: result || undefined,
        error: exitCode !== 0 ? (stderr || stdout) : undefined,
        stdout,
        stderr,
      };
    } catch (error) {
      return {
        exitCode: -1,
        success: false,
        error: error instanceof Error ? error.message : String(error),
        stdout: stdoutLines.join(''),
        stderr: stderrLines.join(''),
      };
    }
  }

  /**
   * Run with streaming output
   */
  async runStreaming(
    args: string[],
    onProgress: (line: string) => void
  ): Promise<BridgeResult> {
    return this.run(args, onProgress);
  }
}

/**
 * Default bridge instance
 */
export const defaultBridge = new PythonBridge();

/**
 * Convenience function for running analyze
 */
export async function analyze(
  options: AnalyzeOptions,
  bridgeOptions?: BridgeOptions
): Promise<BridgeResult> {
  const bridge = new PythonBridge(bridgeOptions);
  return bridge.analyze(options);
}

/**
 * Parse JSON output file
 */
export function parseResultFile(filePath: string): Record<string, unknown> | null {
  try {
    const content = fs.readFileSync(filePath, 'utf-8');
    return parseJsonOutput(content);
  } catch {
    return null;
  }
}
