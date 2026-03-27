#!/usr/bin/env node

/**
 * CLI入口 - 临床事件拓扑图异常检测系统
 * 命令行接口，支持 analyze、visualize、serve 命令
 */

import { Command } from 'commander';
import chalk from 'chalk';
import { analyzeCommand } from '../src/index.js';
import { visualizeCommand } from '../src/index.js';
import { serveCommand } from '../src/index.js';

const program = new Command();

program
  .name('etd')
  .description('临床事件拓扑图异常检测系统 - 从电子病历中提取事件并检测异常结构')
  .version('1.0.0');

// analyze 命令
program
  .command('analyze')
  .description('分析电子病历文件，生成拓扑图和异常报告')
  .requiredOption('-i, --input <path>', '输入病历文件路径（.txt 或 .json）')
  .option('-o, --output <directory>', '输出目录', './output')
  .option('-k, --api-key <key>', 'OpenAI API密钥（也可通过 OPENAI_API_KEY 环境变量设置）')
  .option('-f, --format <format>', '输出格式 (json|html|text)', 'html')
  .option('--no-visualization', '禁用可视化输出')
  .option('-v, --verbose', '显示详细日志')
  .action(async (options) => {
    try {
      await analyzeCommand(options);
    } catch (error) {
      console.error(chalk.red('分析失败:'), error);
      process.exit(1);
    }
  });

// visualize 命令
program
  .command('visualize')
  .description('基于已有分析结果生成可视化拓扑图')
  .requiredOption('-i, --input <path>', '输入分析结果JSON文件路径')
  .option('-o, --output <path>', '输出HTML文件路径', './output/topology.html')
  .option('-v, --verbose', '显示详细日志')
  .action(async (options) => {
    try {
      await visualizeCommand(options);
    } catch (error) {
      console.error(chalk.red('可视化生成失败:'), error);
      process.exit(1);
    }
  });

// serve 命令
program
  .command('serve')
  .description('启动本地HTTP服务器查看HTML报告')
  .option('-p, --port <port>', '服务器端口', '8080')
  .option('-d, --dir <directory>', '报告目录', './output')
  .option('-v, --verbose', '显示详细日志')
  .action(async (options) => {
    try {
      await serveCommand(options);
    } catch (error) {
      console.error(chalk.red('服务器启动失败:'), error);
      process.exit(1);
    }
  });

// 交互式模式
program
  .command('interactive')
  .description('启动交互式分析模式')
  .action(async () => {
    try {
      const readline = await import('readline');
      const rl = readline.createInterface({
        input: process.stdin,
        output: process.stdout
      });

      console.log(chalk.blue('=== 临床事件拓扑图异常检测系统 ==='));
      console.log(chalk.gray('（输入 q 退出）\n'));

      const askInput = (): Promise<string> => {
        return new Promise((resolve) => {
          rl.question(chalk.green('请输入病历文件路径: '), (answer) => {
            resolve(answer);
          });
        });
      };

      let running = true;
      while (running) {
        const inputPath = await askInput();
        if (inputPath.toLowerCase() === 'q') {
          running = false;
          break;
        }

        try {
          await analyzeCommand({
            input: inputPath,
            output: './output',
            format: 'html',
            visualization: true,
            verbose: false
          });
        } catch (error) {
          console.log(chalk.yellow('文件不存在或解析失败，请重试。'));
        }
      }

      rl.close();
      console.log(chalk.blue('再见！'));
    } catch (error) {
      console.error(chalk.red('交互模式错误:'), error);
      process.exit(1);
    }
  });

program.parse();