<?php

/*
 * This file is part of PapiAI,
 * A simple but powerful PHP library for building AI agents.
 *
 * (c) Marcello Duarte <marcello.duarte@gmail.com>
 *
 * For the full copyright and license information, please view the LICENSE
 * file that was distributed with this source code.
 */

declare(strict_types=1);

namespace PapiAI\Google;

use PapiAI\Core\Exception\ProviderException;
use PapiAI\Core\JobStatus;
use PapiAI\Core\VideoResponse;

/**
 * A video job, read from the interaction Google keeps for it.
 *
 * Google holds the finished clip inside the interaction itself, base64-encoded, so the answer that
 * says a job is complete is also the one that carries the video.
 *
 * @see https://ai.google.dev/gemini-api/docs/background-execution
 *
 * @internal
 */
final class VideoJob
{
    private const PROVIDER = 'google';

    /**
     * @param array<array-key, mixed> $interaction The interaction, as Google returns it
     */
    public function __construct(
        private readonly string $id,
        private readonly array $interaction,
    ) {
    }

    /**
     * Running while Google works, completed once it has finished, and failed for every other way
     * a job can end.
     */
    public function status(): JobStatus
    {
        return match ($this->state()) {
            'in_progress' => new JobStatus($this->id, JobStatus::RUNNING),
            'completed' => new JobStatus($this->id, JobStatus::COMPLETED),
            default => new JobStatus($this->id, JobStatus::FAILED, null, $this->reasonItEnded()),
        };
    }

    /**
     * @throws ProviderException When the job is still running, failed, or finished without a video
     */
    public function video(): VideoResponse
    {
        $status = $this->status();

        if ($status->isRunning()) {
            throw new ProviderException(sprintf('Video job "%s" is not complete yet.', $this->id), self::PROVIDER);
        }

        if ($status->isFailed()) {
            throw new ProviderException(
                sprintf('Video job "%s" failed: %s.', $this->id, rtrim((string) $status->error, '.')),
                self::PROVIDER,
            );
        }

        foreach ($this->outputOfType('video') as $part) {
            $bytes = base64_decode((string) ($part['data'] ?? ''), true);

            if (is_string($bytes) && $bytes !== '') {
                return new VideoResponse(
                    $bytes,
                    null,
                    (string) ($part['mime_type'] ?? 'video/mp4'),
                    (string) ($this->interaction['model'] ?? ''),
                    $this->lengthInSeconds(),
                    is_array($this->interaction['usage'] ?? null) ? $this->interaction['usage'] : [],
                );
            }
        }

        throw new ProviderException($this->whyThereIsNoVideo(), self::PROVIDER);
    }

    private function state(): string
    {
        $state = $this->interaction['status'] ?? null;

        return is_string($state) ? $state : 'unknown';
    }

    private function reasonItEnded(): string
    {
        $error = $this->interaction['error'] ?? null;
        $message = is_array($error) ? ($error['message'] ?? null) : null;

        return is_string($message) && $message !== ''
            ? $message
            : sprintf('Google ended the job as "%s".', $this->state());
    }

    private function whyThereIsNoVideo(): string
    {
        $said = trim(implode(' ', array_map(
            static fn (array $part): string => (string) ($part['text'] ?? ''),
            $this->outputOfType('text'),
        )));

        return $said === ''
            ? sprintf('Google returned no video for job "%s".', $this->id)
            : sprintf('Google returned no video for job "%s": %s', $this->id, $said);
    }

    /**
     * @return list<array<array-key, mixed>> The parts of that type the model produced, in order
     */
    private function outputOfType(string $type): array
    {
        $parts = [];

        foreach ($this->listAt($this->interaction, 'steps') as $step) {
            if (($step['type'] ?? null) !== 'model_output') {
                continue;
            }

            foreach ($this->listAt($step, 'content') as $part) {
                if (($part['type'] ?? null) === $type) {
                    $parts[] = $part;
                }
            }
        }

        return $parts;
    }

    /**
     * @param array<array-key, mixed> $holder
     *
     * @return list<array<array-key, mixed>> The arrays held under that key, and nothing else
     */
    private function listAt(array $holder, string $key): array
    {
        $items = [];

        foreach (is_array($holder[$key] ?? null) ? $holder[$key] : [] as $item) {
            if (is_array($item)) {
                $items[] = $item;
            }
        }

        return $items;
    }

    /**
     * The length Google was asked for and echoes back, such as "8s".
     */
    private function lengthInSeconds(): ?float
    {
        $format = $this->interaction['response_format'] ?? null;
        $seconds = is_array($format) && is_string($format['duration'] ?? null) ? rtrim($format['duration'], 's') : '';

        return is_numeric($seconds) ? (float) $seconds : null;
    }
}
