package src;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.Random;
import java.util.Scanner;

public class random_gen {
    private static final char[] CHARACTERS = {'T', 'A', 'C', 'G'};

    public static void main(String[] args) throws IOException {
        Scanner scanner = new Scanner(System.in);
        System.out.print("Enter the number of characters for each file: ");

        if (!scanner.hasNextInt()) {
            throw new IllegalArgumentException("Please enter a non-negative whole number.");
        }

        int count = scanner.nextInt();
        if (count < 0) {
            throw new IllegalArgumentException("Please enter a non-negative whole number.");
        }

        Random random = new Random();
        writeRandomCharacters("file1.txt", count, random);
        writeRandomCharacters("file2.txt", count, random);
        System.out.println("Wrote " + count + " characters to file1.txt and file2.txt.");
    }

    private static void writeRandomCharacters(String filename, int count, Random random)
            throws IOException {
        StringBuilder contents = new StringBuilder(count);
        for (int i = 0; i < count; i++) {
            contents.append(CHARACTERS[random.nextInt(CHARACTERS.length)]);
        }
        Files.write(Paths.get(filename), contents.toString().getBytes(StandardCharsets.US_ASCII));
    }
}
