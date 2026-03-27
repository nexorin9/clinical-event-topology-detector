/**
 * 主程序 - 临床事件拓扑图异常检测系统
 * TypeScript/Node.js CLI 入口模块
 */

import { spawn } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as http from 'http';
import chalk from 'chalk';
import { load } from 'jinja2';
import type { AnalyzeOptions, VisualizeOptions, ServeOptions, ETDRCConfig } from './types.js';

// 加载 jinja2 模板环境
const templateDir = path.join(process.cwd(), 'templates');

// 配置文件名
const CONFIG_FILE_NAME = '.etdrc.json';

/**
 * 加载配置文件
 * 从用户主目录或当前目录查找 .etdrc.json
 */
function loadConfig(): ETDRCConfig {
  const possiblePaths = [
    path.join(process.cwd(), CONFIG_FILE_NAME),
    path.join(process.env.HOME || process.env.USERPROFILE || '', CONFIG_FILE_NAME),
    path.join(process.env.HOME || process.env.USERPROFILE || '', '.config', 'etd', 'config.json'),
  ];

  for (const configPath of possiblePaths) {
    try {
      if (fs.existsSync(configPath)) {
        const content = fs.readFileSync(configPath, 'utf-8');
        const config = JSON.parse(content) as ETDRCConfig;
        if (process.env.DEBUG || process.env.ETD_DEBUG) {
          console.log(chalk.gray(`已加载配置文件: ${configPath}`));
        }
        return config;
      }
    } catch (error) {
      // 忽略读取错误，继续尝试下一个路径
    }
  }

  return {};
}

/**
 * 合并配置选项
 * CLI参数优先于配置文件
 */
function mergeWithConfig(options: Record<string, unknown>, config: ETDRCConfig): Record<string, unknown> {
  return {
    ...config,
    ...options,
  };
}

/**
 * 列出输出目录中的文件
 */
function listOutputFiles(outputDir: string): string[] {
  try {
    if (!fs.existsSync(outputDir)) {
      return [];
    }
    const files = fs.readdirSync(outputDir);
    const relevantFiles = files.filter(f =>
      !f.startsWith('.') &&
      (f.endsWith('.html') || f.endsWith('.json') || f.endsWith('.txt') || f.endsWith('.png'))
    );
    return relevantFiles.map(f => path.join(outputDir, f));
  } catch {
    return [];
  }
}

/**
 * 执行 Python CLI
 */
async function runPythonCLI(args: string[]): Promise<string> {
  return new Promise((resolve, reject) => {
    const pythonProcess = spawn('python', ['-m', 'src.cli', ...args], {
      cwd: process.cwd(),
      shell: true,
      stdio: 'pipe'
    });

    let stdout = '';
    let stderr = '';

    pythonProcess.stdout?.on('data', (data) => {
      stdout += data.toString();
    });

    pythonProcess.stderr?.on('data', (data) => {
      stderr += data.toString();
    });

    pythonProcess.on('close', (code) => {
      if (code === 0) {
        resolve(stdout);
      } else {
        reject(new Error(stderr || `Python进程退出码: ${code}`));
      }
    });

    pythonProcess.on('error', (err) => {
      reject(err);
    });
  });
}

/**
 * analyze 命令实现
 */
export async function analyzeCommand(options: AnalyzeOptions): Promise<void> {
  // 加载配置文件
  const config = loadConfig();

  // 合并配置（CLI参数优先）
  const mergedOptions: Record<string, unknown> = {
    ...config,
    ...options,
  };

  const input = mergedOptions.input as string;
  const output = (mergedOptions.output as string) || './output';
  const apiKey = mergedOptions.apiKey as string | undefined;
  const format = (mergedOptions.format as 'json' | 'html' | 'text') || 'html';
  const visualization = mergedOptions.visualization !== false;
  const verbose = mergedOptions.verbose === true;

  // 验证输入文件
  if (!fs.existsSync(input)) {
    throw new Error(`输入文件不存在: ${input}`);
  }

  console.log(chalk.blue('开始分析病历文件...'));
  console.log(chalk.gray(`输入: ${input}`));
  console.log(chalk.gray(`输出目录: ${output}`));

  // 确保输出目录存在
  if (!fs.existsSync(output)) {
    fs.mkdirSync(output, { recursive: true });
  }

  // 构建 Python CLI 参数
  const pythonArgs: string[] = [
    '--input', input,
    '--output', output,
    '--format', format
  ];

  if (!visualization) {
    pythonArgs.push('--no-visualization');
  }

  if (verbose) {
    pythonArgs.push('--verbose');
  }

  if (apiKey) {
    pythonArgs.push('--api-key', apiKey);
  }

  try {
    // 调用 Python CLI
    const result = await runPythonCLI(pythonArgs);
    console.log(chalk.green('✓ 分析完成'));

    // 显示输出文件列表
    const outputFiles = listOutputFiles(output);
    if (outputFiles.length > 0) {
      console.log(chalk.blue('输出文件:'));
      outputFiles.forEach(file => {
        const fileName = path.basename(file);
        console.log(chalk.gray(`  - ${fileName}`));
      });
    }

    if (verbose) {
      console.log(result);
    }
  } catch (error) {
    // 如果 Python CLI 调用失败，输出友好的错误信息
    console.log(chalk.yellow('提示: Python后端未安装或配置错误'));
    console.log(chalk.gray('请先安装Python依赖: pip install -r requirements.txt'));
    throw error;
  }
}

/**
 * visualize 命令实现
 */
export async function visualizeCommand(options: VisualizeOptions): Promise<void> {
  // 加载配置文件
  const config = loadConfig();

  // 合并配置（CLI参数优先）
  const mergedOptions: Record<string, unknown> = {
    ...config,
    ...options,
  };

  const input = mergedOptions.input as string;
  const output = (mergedOptions.output as string) || './output/topology.html';
  const verbose = mergedOptions.verbose === true;

  if (!fs.existsSync(input)) {
    throw new Error(`输入文件不存在: ${input}`);
  }

  console.log(chalk.blue('生成拓扑图可视化...'));

  // 读取分析结果
  const analysisResult = JSON.parse(fs.readFileSync(input, 'utf-8'));

  // 使用 jinja2 模板渲染
  try {
    const templatePath = path.join(templateDir, 'report_template.html');
    if (fs.existsSync(templatePath)) {
      const templateContent = fs.readFileSync(templatePath, 'utf-8');
      const jinjaEnv = new load.Environment(new load.FileSystemLoader(templateDir));
      const template = jinjaEnv.getTemplate('report_template.html');
      const html = template.render({
        title: '临床事件拓扑图',
        data: analysisResult,
        timestamp: new Date().toISOString()
      });

      fs.writeFileSync(output, html, 'utf-8');
      console.log(chalk.green(`✓ 可视化已生成: ${output}`));
    } else {
      console.log(chalk.yellow('警告: 模板文件不存在'));
    }
  } catch (error) {
    if (verbose) {
      console.error(error);
    }
    throw new Error('可视化生成失败');
  }
}

/**
 * serve 命令实现
 */
export async function serveCommand(options: ServeOptions): Promise<void> {
  // 加载配置文件
  const config = loadConfig();

  // 合并配置（CLI参数优先）
  const mergedOptions: Record<string, unknown> = {
    ...config,
    ...options,
  };

  const port = (mergedOptions.port as string) || '8080';
  const dir = (mergedOptions.dir as string) || './output';

  const staticDir = path.resolve(dir);

  if (!fs.existsSync(staticDir)) {
    throw new Error(`目录不存在: ${staticDir}`);
  }

  const server = http.createServer((req, res) => {
    let filePath = path.join(staticDir, req.url === '/' ? 'index.html' : req.url);

    // 安全检查：防止路径遍历
    if (!filePath.startsWith(staticDir)) {
      res.writeHead(403);
      res.end('Forbidden');
      return;
    }

    const extname = path.extname(filePath);
    const contentTypes: Record<string, string> = {
      '.html': 'text/html',
      '.js': 'text/javascript',
      '.css': 'text/css',
      '.json': 'application/json',
      '.png': 'image/png',
      '.jpg': 'image/jpeg',
      '.svg': 'image/svg+xml'
    };

    const contentType = contentTypes[extname] || 'application/octet-stream';

    fs.readFile(filePath, (err, content) => {
      if (err) {
        if (err.code === 'ENOENT') {
          res.writeHead(404);
          res.end('File not found');
        } else {
          res.writeHead(500);
          res.end('Server error');
        }
      } else {
        res.writeHead(200, { 'Content-Type': contentType });
        res.end(content);
      }
    });
  });

  server.listen(Number(port), () => {
    console.log(chalk.green(`✓ 服务器已启动`));
    console.log(chalk.blue(`访问地址: http://localhost:${port}`));
    console.log(chalk.gray(`静态文件目录: ${staticDir}`));
    console.log(chalk.gray('按 Ctrl+C 停止服务器'));
  });

  // 处理优雅退出
  process.on('SIGINT', () => {
    console.log(chalk.yellow('\n正在关闭服务器...'));
    server.close(() => {
      console.log(chalk.green('服务器已关闭'));
      process.exit(0);
    });
  });
}

// 默认导出
export default {
  analyzeCommand,
  visualizeCommand,
  serveCommand
};