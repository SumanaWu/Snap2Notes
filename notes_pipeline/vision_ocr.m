#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#import <ImageIO/ImageIO.h>

// Native macOS OCR. No cloud requests; input orientation is baked into the pixels.
int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc != 2) { fprintf(stderr, "usage: vision_ocr image\n"); return 1; }
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        CGImageSourceRef source = CGImageSourceCreateWithURL((__bridge CFURLRef)url, NULL);
        if (!source) { fprintf(stderr, "Cannot open image\n"); return 1; }
        CGImageRef image = CGImageSourceCreateImageAtIndex(source, 0, NULL);
        if (!image) { CFRelease(source); return 1; }
        double width = CGImageGetWidth(image), height = CGImageGetHeight(image);
        VNRecognizeTextRequest *request = [[VNRecognizeTextRequest alloc] init];
        request.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
        request.recognitionLanguages = @[@"en-US", @"zh-Hans"];
        request.usesLanguageCorrection = YES;
        request.minimumTextHeight = 0.003;
        VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithCGImage:image options:@{}];
        NSError *error = nil;
        if (![handler performRequests:@[request] error:&error]) {
            fprintf(stderr, "%s\n", error.description.UTF8String);
            CGImageRelease(image); CFRelease(source); return 2;
        }
        NSMutableArray *lines = [NSMutableArray array];
        for (VNRecognizedTextObservation *observation in request.results) {
            VNRecognizedText *text = [[observation topCandidates:1] firstObject];
            if (!text) continue;
            CGRect r = observation.boundingBox;
            NSMutableArray *words = [NSMutableArray array];
            NSRegularExpression *regex = [NSRegularExpression regularExpressionWithPattern:@"\\S+" options:0 error:nil];
            for (NSTextCheckingResult *match in [regex matchesInString:text.string options:0 range:NSMakeRange(0,text.string.length)]) {
                NSError *wordError = nil;
                VNRectangleObservation *wordBox = [text boundingBoxForRange:match.range error:&wordError];
                if (!wordBox) continue;
                CGRect w = wordBox.boundingBox;
                [words addObject:@{@"text":[text.string substringWithRange:match.range],
                    @"bbox":@[@(w.origin.x*width),@((1-w.origin.y-w.size.height)*height),
                              @((w.origin.x+w.size.width)*width),@((1-w.origin.y)*height)]}];
            }
            [lines addObject:@{@"text":text.string, @"confidence":@(text.confidence),
                @"words":words,
                @"bbox":@[@(r.origin.x * width), @((1 - r.origin.y - r.size.height) * height),
                          @((r.origin.x + r.size.width) * width), @((1 - r.origin.y) * height)]}];
        }
        NSData *json = [NSJSONSerialization dataWithJSONObject:lines options:0 error:&error];
        if (!json) { fprintf(stderr, "%s\n", error.description.UTF8String); return 2; }
        fwrite(json.bytes, 1, json.length, stdout);
        printf("\n");
        CGImageRelease(image); CFRelease(source);
    }
    return 0;
}
