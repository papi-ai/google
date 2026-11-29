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

use PapiAI\Core\Contracts\VideoProviderInterface;
use PapiAI\Core\Exception\ProviderException;
use PapiAI\Core\VideoResponse;
use PapiAI\Google\GoogleProvider;

/**
 * Stands in for the network: records what is sent and answers from a script.
 */
class TestableVideoProvider extends GoogleProvider
{
    /** @var list<string> */
    public array $urls = [];

    /** @var list<array<string, mixed>> */
    public array $payloads = [];

    /** @var array<string, mixed> */
    public array $startResponse = ['id' => 'v1_job', 'status' => 'in_progress'];

    /** @var list<array<string, mixed>> answers to the job being read, consumed in order */
    public array $jobResponses = [];

    public int $pauseCalls = 0;

    protected function request(string $url, array $payload): array
    {
        $this->urls[] = $url;
        $this->payloads[] = $payload;

        return $this->startResponse;
    }

    protected function getRequest(string $url): array
    {
        $this->urls[] = $url;

        return array_shift($this->jobResponses) ?? [];
    }

    protected function deleteRequest(string $url): void
    {
        $this->urls[] = 'DELETE ' . $url;
    }

    protected function pause(int $seconds): void
    {
        ++$this->pauseCalls;
    }
}

/**
 * @param array<string, mixed> $with
 *
 * @return array<string, mixed>
 */
function finishedVideoJob(string $bytes = 'clip-bytes', array $with = []): array
{
    return $with + [
        'id' => 'v1_job',
        'status' => 'completed',
        'model' => 'gemini-omni-1.2-flash',
        'usage' => ['total_output_tokens' => 5793],
        'response_format' => ['type' => 'video', 'duration' => '3s'],
        'steps' => [
            ['type' => 'user_input', 'content' => [['type' => 'text', 'text' => 'a cat surfing']]],
            ['type' => 'thought', 'signature' => 'abc'],
            ['type' => 'model_output', 'content' => [
                ['type' => 'video', 'mime_type' => 'video/mp4', 'data' => base64_encode($bytes)],
            ]],
        ],
    ];
}

describe('GoogleProvider video generation', function () {
    beforeEach(function () {
        $this->provider = new TestableVideoProvider('test-api-key');
    });

    it('implements VideoProviderInterface and supports video generation', function () {
        expect($this->provider)->toBeInstanceOf(VideoProviderInterface::class);
        expect($this->provider->supportsVideoGeneration())->toBeTrue();
    });

    describe('startVideo', function () {
        it('starts a background interaction on Gemini Omni and returns its id', function () {
            $jobId = $this->provider->startVideo('a cat surfing');

            expect($jobId)->toBe('v1_job');
            expect($this->provider->urls)->toBe(['https://generativelanguage.googleapis.com/v1beta/interactions']);
            expect($this->provider->payloads[0])->toBe([
                'model' => 'gemini-omni-1.2-flash',
                'input' => 'a cat surfing',
                'background' => true,
                'response_format' => ['type' => 'video'],
            ]);
        });

        it('sends the shape, length and resolution asked for', function () {
            $this->provider->startVideo('vineyards at sunrise', [
                'aspectRatio' => '16:9',
                'durationSeconds' => 8,
                'resolution' => '1080p',
            ]);

            expect($this->provider->payloads[0]['response_format'])->toBe([
                'type' => 'video',
                'aspect_ratio' => '16:9',
                'duration' => '8s',
                'resolution' => '1080p',
            ]);
        });

        it('sends an image ahead of the prompt', function (array $options, string $mimeType) {
            $this->provider->startVideo('bring this drawing to life', $options);

            expect($this->provider->payloads[0]['input'])->toBe([
                ['type' => 'image', 'data' => 'base64seed', 'mime_type' => $mimeType],
                ['type' => 'text', 'text' => 'bring this drawing to life'],
            ]);
        })->with([
            'a PNG unless told otherwise' => [['image' => 'base64seed'], 'image/png'],
            'the type it is given' => [['image' => 'base64seed', 'imageMimeType' => 'image/jpeg'], 'image/jpeg'],
        ]);

        it('honours a custom model', function () {
            $this->provider->startVideo('a bird', ['model' => 'gemini-omni-2-flash']);

            expect($this->provider->payloads[0]['model'])->toBe('gemini-omni-2-flash');
        });

        it('refuses an option Gemini Omni has no equivalent for', function (array $options, string $message) {
            expect(fn () => $this->provider->startVideo('a dog', $options))->toThrow(ProviderException::class, $message);
            expect($this->provider->payloads)->toBe([]);
        })->with([
            'a negative prompt' => [['negativePrompt' => 'blurry'], 'Gemini Omni takes no "negativePrompt". Say what to leave out in the prompt itself.'],
            'a frame rate of its own' => [['fps' => 30], 'Gemini Omni films at 24 frames per second, so "fps" of 30 cannot be honoured.'],
        ]);

        it('accepts the one frame rate there is', function () {
            $this->provider->startVideo('a dog', ['fps' => 24]);

            expect($this->provider->payloads[0]['response_format'])->toBe(['type' => 'video']);
        });

        it('throws when Google returns no job id', function () {
            $this->provider->startResponse = ['status' => 'in_progress'];

            expect(fn () => $this->provider->startVideo('x'))
                ->toThrow(ProviderException::class, 'Google did not return a job ID for the video.');
        });
    });

    describe('videoStatus', function () {
        it('reads the job by its id', function () {
            $this->provider->jobResponses = [['id' => 'v1_job', 'status' => 'in_progress']];

            $status = $this->provider->videoStatus('v1_job');

            expect($status->jobId)->toBe('v1_job');
            expect($this->provider->urls)->toBe(['https://generativelanguage.googleapis.com/v1beta/interactions/v1_job']);
        });

        it('keeps an id from reaching any other path', function () {
            $this->provider->jobResponses = [['status' => 'in_progress']];

            $this->provider->videoStatus('../models?x=1');

            expect($this->provider->urls[0])->toEndWith('/interactions/..%2Fmodels%3Fx%3D1');
        });

        it('reports running while Google is still at work', function () {
            $this->provider->jobResponses = [['id' => 'v1_job', 'status' => 'in_progress']];

            expect($this->provider->videoStatus('v1_job')->isRunning())->toBeTrue();
        });

        it('reports completed once the video is ready', function () {
            $this->provider->jobResponses = [finishedVideoJob()];

            $status = $this->provider->videoStatus('v1_job');

            expect($status->isCompleted())->toBeTrue();
            expect($status->error)->toBeNull();
        });

        it('reports failed and says why', function (array $job, string $error) {
            $this->provider->jobResponses = [$job];

            $status = $this->provider->videoStatus('v1_job');

            expect($status->isFailed())->toBeTrue();
            expect($status->error)->toBe($error);
        })->with([
            'with the reason Google gives' => [['status' => 'failed', 'error' => ['code' => 'resource_exhausted', 'message' => 'Quota exceeded']], 'Quota exceeded'],
            'with the state when there is no reason' => [['status' => 'cancelled'], 'Google ended the job as "cancelled".'],
            'for a state no video job can leave' => [['status' => 'requires_action'], 'Google ended the job as "requires_action".'],
            'for an answer without a state' => [[], 'Google ended the job as "unknown".'],
        ]);
    });

    describe('fetchVideo', function () {
        it('returns the clip with its type, model, length and usage', function () {
            $this->provider->jobResponses = [finishedVideoJob('clip-bytes')];

            $video = $this->provider->fetchVideo('v1_job');

            expect($video)->toBeInstanceOf(VideoResponse::class);
            expect($video->data)->toBe('clip-bytes');
            expect($video->uri)->toBeNull();
            expect($video->mimeType)->toBe('video/mp4');
            expect($video->model)->toBe('gemini-omni-1.2-flash');
            expect($video->durationSeconds)->toBe(3.0);
            expect($video->usage)->toBe(['total_output_tokens' => 5793]);
        });

        it('leaves the length unknown when Google does not echo one', function () {
            $this->provider->jobResponses = [finishedVideoJob('clip-bytes', ['response_format' => ['type' => 'video']])];

            expect($this->provider->fetchVideo('v1_job')->durationSeconds)->toBeNull();
        });

        it('throws while the job is still running', function () {
            $this->provider->jobResponses = [['id' => 'v1_job', 'status' => 'in_progress']];

            expect(fn () => $this->provider->fetchVideo('v1_job'))
                ->toThrow(ProviderException::class, 'Video job "v1_job" is not complete yet.');
        });

        it('throws with the reason when the job failed', function () {
            $this->provider->jobResponses = [['status' => 'failed', 'error' => ['message' => 'Quota exceeded.']]];

            expect(fn () => $this->provider->fetchVideo('v1_job'))
                ->toThrow(ProviderException::class, 'Video job "v1_job" failed: Quota exceeded.');
        });

        it('throws with what the model said when it made no video', function () {
            $this->provider->jobResponses = [finishedVideoJob('', ['steps' => [
                ['type' => 'model_output', 'content' => [['type' => 'text', 'text' => 'I cannot film that.']]],
            ]])];

            expect(fn () => $this->provider->fetchVideo('v1_job'))
                ->toThrow(ProviderException::class, 'Google returned no video for job "v1_job": I cannot film that.');
        });

        it('throws when a finished job holds nothing at all', function () {
            $this->provider->jobResponses = [['id' => 'v1_job', 'status' => 'completed']];

            expect(fn () => $this->provider->fetchVideo('v1_job'))
                ->toThrow(ProviderException::class, 'Google returned no video for job "v1_job".');
        });
    });

    describe('deleteVideo', function () {
        it('has Google delete the job it stored', function () {
            $this->provider->deleteVideo('v1_job');

            expect($this->provider->urls)->toBe(['DELETE https://generativelanguage.googleapis.com/v1beta/interactions/v1_job']);
        });

        it('keeps an id from reaching any other path', function () {
            $this->provider->deleteVideo('../models?x=1');

            expect($this->provider->urls[0])->toEndWith('/interactions/..%2Fmodels%3Fx%3D1');
        });
    });

    describe('generateVideo (blocking)', function () {
        it('waits for the job and returns the clip from the answer that finished it', function () {
            $this->provider->jobResponses = [
                ['id' => 'v1_job', 'status' => 'in_progress'],
                ['id' => 'v1_job', 'status' => 'in_progress'],
                finishedVideoJob('clip-bytes'),
            ];

            $video = $this->provider->generateVideo('a cat surfing', ['durationSeconds' => 3]);

            expect($video->data)->toBe('clip-bytes');
            expect($this->provider->pauseCalls)->toBe(2);
            expect($this->provider->jobResponses)->toBe([]);
            expect($this->provider->payloads[0]['response_format'])->toBe(['type' => 'video', 'duration' => '3s']);
        });

        it('throws when generation fails', function () {
            $this->provider->jobResponses = [['status' => 'failed', 'error' => ['message' => 'Blocked by the safety filter']]];

            expect(fn () => $this->provider->generateVideo('x'))
                ->toThrow(ProviderException::class, 'Video job "v1_job" failed: Blocked by the safety filter.');
        });

        it('throws when the job outlasts the time allowed', function () {
            $this->provider->jobResponses = [['id' => 'v1_job', 'status' => 'in_progress']];

            expect(fn () => $this->provider->generateVideo('x', ['pollTimeoutSeconds' => 0]))
                ->toThrow(ProviderException::class, 'Video job "v1_job" was still running after 0 seconds.');
        });
    });
});
